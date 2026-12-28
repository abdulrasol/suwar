# Training face recognition on your own faces

The app tells people apart with a face model. This teaches it from the people
you named and corrected, on your own computer: Mac, Linux or Windows with
Python 3.10 or newer. It uses an Apple or NVIDIA graphics chip if there is one,
and the processor otherwise. Nothing is uploaded.

It changes who the app takes two faces to be. It does not change which faces are
found: the app has no way to mark a face it missed.

## Before

In the app, name the people you care about, merge their groups and move away
faces that are wrong. Every family member who looks like another should have a
name, so that the training learns to tell them apart. Some 30 faces or more for
each person works best.

## Steps

1. On the phone: More, Better face recognition, Export faces. Send the file to
   the computer (AirDrop, a cable or your own cloud).
2. On the computer, once: get the tool, either the
   [training folder](https://github.com/abdulrasol/suwar/tree/main/training) of
   the public repository or `suwar-training.zip` from the
   [releases page](https://github.com/abdulrasol/suwar/releases/latest)
   (unzip it). Then, in that folder:

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

   On Windows, write `py` for `python3` and `.venv\Scripts\` for `.venv/bin/`.
   For an NVIDIA chip on Windows, install torch as
   [pytorch.org](https://pytorch.org/get-started/locally/) shows.

3. Each time:

   ```sh
   .venv/bin/python train.py ~/Downloads/faces-2026-12-27.suwarfaces
   ```

   The first run downloads the model to train (37 MB). It prints how often the
   app was right before and after, on faces it did not learn from, and writes a
   `.suwarmodel` file next to the export.
4. Send that file to the phone. In the app: More, Better face recognition, Add
   the training result. Do the same on your other phone.

Save a people backup first. Using a result may join groups the app now takes for
one person, and going back to the built-in recognition does not part them again.

## What it does

- Sets how alike a face must be to join a person you named, from your own faces.
  People without a name keep the app's usual limit.
- Retrains the last layers of the model (SFace), and keeps them only if they do
  better on the faces held back for testing. The new model stays close to the
  old one, so the phone does not scan its photos again.

The export holds small pictures of faces (112 pixels) and numbers. It has no
names, places, dates or whole photos, and it is not locked, so delete it when
done. A model trained on your family should not be put in the app's repository
or a release.

`--no-training` only sets the limit, which takes seconds.
