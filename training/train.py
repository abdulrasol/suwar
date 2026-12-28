#!/usr/bin/env python3
"""Learns from the faces the user named and corrected in the app.

Reads the file the app exports, and writes the file the app imports: the limits
for "this is the same person", and a retrained face model when training really
did better on faces it had not seen. Everything stays on this computer.
"""

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

from sface import SFace

HERE = Path(__file__).resolve().parent
# What the app runs now, and the same model before it was made small, to train.
# Beside this file in the download, and among the app's files in its repository.
APP_MODEL = HERE / "match_faces.onnx"
if not APP_MODEL.exists():
    APP_MODEL = HERE.parent.parent / "assets" / "models" / "match_faces.onnx"
BASE_URL = (
    "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
    "face_recognition_sface_2021dec.onnx"
)
BASE_MODEL = HERE / "face_recognition_sface_2021dec.onnx"
# The app's limits without any tuning.
JOIN_LIMIT, MERGE_LIMIT = 0.55, 0.60
# Never looser than this, however well it did here.
LOWEST_LIMIT = 0.42
# The share of strangers both models are allowed to mistake, to compare them
# fairly: a model that only gives higher scores gains nothing by this.
STRANGER_SHARE = 0.002


class Faces:
    """The exported faces, and how they are split for learning and testing."""

    def __init__(self, path, seed):
        with zipfile.ZipFile(path) as file:
            data = json.loads(file.read("data.json"))
            if data.get("format") != 1:
                sys.exit("This export is from another version of the app.")
            faces = data["faces"]
            self.crops = np.stack(
                [
                    np.asarray(
                        Image.open(io.BytesIO(file.read(f"crops/{f['id']}.png")))
                        .convert("RGB")
                    )
                    for f in faces
                ]
            )
        self.person = np.array(
            [f["person"] if f["named"] else -1 for f in faces], dtype=np.int64
        )
        self.photo = np.array([f["photo"] for f in faces])
        self.confirmed = np.array([f["confirmed"] for f in faces])
        rng = np.random.default_rng(seed)

        # Whole photos go to one side, so that a face is never tested against
        # itself. A third of the photos is kept for testing.
        photos = np.unique(self.photo)
        rng.shuffle(photos)
        testing = np.isin(self.photo, photos[: len(photos) // 3])

        self.people = []
        learn, test, labels, expected = [], [], [], []
        for person in np.unique(self.person[self.person >= 0]):
            at = np.flatnonzero(self.person == person)
            train_at, test_at = at[~testing[at]], at[testing[at]]
            if len(train_at) < 2:
                continue
            learn += list(train_at)
            labels += [len(self.people)] * len(train_at)
            test += list(test_at)
            expected += [len(self.people)] * len(test_at)
            self.people.append(person)
        self.learn, self.labels = np.array(learn), np.array(labels)
        self.test, self.expected = np.array(test), np.array(expected)

    def strangers(self, embeddings):
        """Faces that very likely are none of the named people.

        Among faces without a name there may be ones of a named person that
        the app missed, so those that look like one are left out.
        """
        others = np.flatnonzero(self.person < 0)
        if len(others) == 0 or not self.people:
            return others
        centres = centres_of(embeddings, self.learn, self.labels)
        return others[(embeddings[others] @ centres.T).max(1) < 0.35]


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def centres_of(embeddings, at, labels):
    return normalize(
        np.stack(
            [embeddings[at[labels == k]].sum(0) for k in range(labels.max() + 1)]
        )
    )


def run_onnx(path, crops):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(path), options, ["CPUExecutionProvider"])
    out = [
        session.run(None, {"data": c.transpose(2, 0, 1)[None].astype(np.float32)})
        for c in crops
    ]
    return normalize(np.concatenate([o[0] for o in out]))


def measure(embeddings, faces, strangers, limit=None):
    """How many test faces land on the right person, at [limit] or at the limit
    that lets in [STRANGER_SHARE] of the strangers."""
    centres = centres_of(embeddings, faces.learn, faces.labels)
    test = embeddings[faces.test] @ centres.T
    other = (embeddings[strangers] @ centres.T).max(1)
    if limit is None:
        limit = float(np.quantile(other, 1 - STRANGER_SHARE))
    named = test.max(1) >= limit
    right = test.argmax(1) == faces.expected
    corrected = faces.confirmed[faces.test]
    return {
        "limit": limit,
        "found": float(np.mean(named & right)),
        "wrong": float(np.mean(named & ~right)),
        "strangers": float(np.mean(other >= limit)),
        "corrected": float(np.mean((named & right)[corrected]))
        if corrected.any()
        else None,
    }


def choose_limit(embeddings, faces, strangers):
    """The loosest limit that mistook almost nobody among the faces it may look
    at. Judged on the learning side only, so that the test stays honest."""
    centres = centres_of(embeddings, faces.learn, faces.labels)
    scores = embeddings[faces.learn] @ centres.T
    scores[np.arange(len(faces.learn)), faces.labels] = -1
    lookalike = scores.max(1)
    other = (embeddings[strangers] @ centres.T).max(1)
    highest = np.quantile(np.concatenate([lookalike, other]), 1 - STRANGER_SHARE)
    return round(float(np.clip(highest + 0.02, LOWEST_LIMIT, JOIN_LIMIT)), 3)


def augment(x, generator):
    """Mirrored, lighter or darker, moved a little and sometimes blurred, as the
    same face is in other photos."""
    n = len(x)

    def random(*size):
        return torch.rand(size, generator=generator).to(x.device)

    x = torch.where(random(n, 1, 1, 1) < 0.5, x.flip(3), x)
    x = x * (0.7 + 0.6 * random(n, 1, 1, 1)) + 30 * (random(n, 1, 1, 1) - 0.5)
    dx, dy = torch.randint(-4, 5, (2,), generator=generator).tolist()
    x = torch.roll(x, (dy, dx), (2, 3))
    small = F.interpolate(x, 48, mode="bilinear")
    small = F.interpolate(small, 112, mode="bilinear")
    return torch.where(random(n, 1, 1, 1) < 0.3, small, x).clamp(0, 255)


def embed(model, crops, device):
    with torch.no_grad():
        out = [
            model(to_input(crops[i : i + 64], device)).cpu().numpy()
            for i in range(0, len(crops), 64)
        ]
    return normalize(np.concatenate(out))


def to_input(crops, device):
    return torch.from_numpy(crops.transpose(0, 3, 1, 2).astype(np.float32)).to(device)


def train(faces, strangers, epochs, device, seed):
    """Retrains the last layers: faces of one person closer, others apart, and
    not far from the old model, so that what the app has saved still counts."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = SFace(str(BASE_MODEL)).to(device)
    old = torch.from_numpy(embed(model, faces.crops, device)).to(device)
    learned = model.freeze_below(13)
    optimizer = torch.optim.AdamW(learned, lr=5e-5, weight_decay=0)
    labels = torch.from_numpy(faces.labels)
    steps = epochs * ((len(faces.learn) + 47) // 48)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for epoch in range(epochs):
        for batch in torch.randperm(len(faces.learn), generator=generator).split(48):
            mine = faces.learn[batch.numpy()]
            pick = torch.randint(0, len(strangers), (32,), generator=generator)
            at = np.concatenate([mine, strangers[pick.numpy()]])
            z = model(augment(to_input(faces.crops[at], device), generator))
            z = F.normalize(z, dim=1)
            named, other = z[: len(mine)], z[len(mine) :]
            y = labels[batch].to(device)
            alike = named @ named.T
            same = y[:, None] == y[None]
            twice = ~torch.eye(len(mine), dtype=torch.bool, device=device)
            together = same & twice
            pull = F.relu(0.75 - alike[together]).mean() if together.any() else 0
            apart = torch.cat([alike[~same], (named @ other.T).flatten()])
            push = F.relu(apart - 0.25).topk(min(64, len(apart))).values.mean()
            stay = (1 - (z * old[at]).sum(1)).mean()
            loss = pull + 2 * push + 2 * stay
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"  round {epoch + 1} of {epochs}", flush=True)
    return model.eval()


def percent(value):
    return "–" if value is None else f"{100 * value:.1f}%"


def report(title, result):
    print(
        f"{title:<34} right {percent(result['found'])}"
        f"  wrong person {percent(result['wrong'])}"
        f"  strangers let in {percent(result['strangers'])}"
        f"  of your corrections {percent(result['corrected'])}"
        f"  (limit {result['limit']:.3f})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="the .suwarfaces file")
    parser.add_argument("-o", "--out", type=Path, help="the .suwarmodel to write")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-training", action="store_true", help="only the limits")
    args = parser.parse_args()

    faces = Faces(args.export, args.seed)
    if len(faces.people) < 2 or len(faces.test) < 20:
        sys.exit(
            "Too few named faces to learn from: name at least 2 people with "
            "some 30 faces each in the app, then export again."
        )
    before = run_onnx(APP_MODEL, faces.crops)
    strangers = faces.strangers(before)
    if len(strangers) < 100:
        sys.exit(
            f"Only {len(strangers)} faces of other people, too few to tell "
            "whether a change is safe. Scan more photos, then export again."
        )
    np.random.default_rng(args.seed).shuffle(strangers)
    half = len(strangers) // 2
    learn_others, test_others = strangers[:half], strangers[half:]
    print(
        f"{len(faces.people)} people, {len(faces.learn)} faces to learn from, "
        f"{len(faces.test)} to test, {len(strangers)} of other people.\n"
    )

    now = measure(before, faces, test_others, JOIN_LIMIT)
    fair = measure(before, faces, test_others)
    limit = choose_limit(before, faces, learn_others)
    tuned = measure(before, faces, test_others, limit)

    model = None
    if not args.no_training:
        if not BASE_MODEL.exists():
            print("Downloading the model to train (37 MB, once)...")
            part = BASE_MODEL.with_suffix(".part")
            urllib.request.urlretrieve(BASE_URL, part)
            part.rename(BASE_MODEL)
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        print(f"Training on {'the processor' if device == 'cpu' else 'the graphics chip'}:")
        model = train(faces, learn_others, args.rounds, device, args.seed)
        after = embed(model, faces.crops, device)
        trained_fair = measure(after, faces, test_others)
        print()

    print("On faces that were not used for learning:")
    report("The app now", now)
    report("Same model, limit from your edits", tuned)
    use_model = False
    if model is not None:
        new_limit = choose_limit(after, faces, learn_others)
        trained = measure(after, faces, test_others, new_limit)
        report("Trained model, its own limit", trained)
        # Compared at the same share of strangers let in.
        gain = trained_fair["found"] - fair["found"]
        print(
            f"\nAt the same share of strangers, training changes the right ones "
            f"by {100 * gain:+.1f} points."
        )
        # Fewer than two faces more is chance.
        use_model = (
            gain * len(faces.test) >= 1.5
            and trained["found"] >= tuned["found"]
            and trained["wrong"] <= tuned["wrong"] + 0.002
        )

    out = args.out or args.export.with_suffix(".suwarmodel")
    info = {"format": 1, "joinLimit": limit, "mergeLimit": MERGE_LIMIT}
    weights = None
    if use_model:
        temporary = out.with_suffix(".onnx")
        model.to("cpu").save(temporary)
        weights = temporary.read_bytes()
        temporary.unlink()
        info["joinLimit"] = new_limit
        info["model"] = hashlib.sha256(weights).hexdigest()[:16]
    info["mergeLimit"] = round(min(MERGE_LIMIT, info["joinLimit"] + 0.05), 3)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as file:
        file.writestr("model.json", json.dumps(info))
        if weights:
            file.writestr("match_faces.onnx", weights)
    kept = "the trained model and its limits" if use_model else "new limits only"
    if model is not None and not use_model:
        print("Training did not do clearly better, so the model stays.")
    print(f"\nWrote {out}, with {kept}. Open it in the app.")


if __name__ == "__main__":
    main()
