"""SFace in PyTorch, run straight from its ONNX graph.

The trained weights are written back into that same graph, so the app gets a
file with the same inputs and outputs as the one it has.
"""

import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

class SFace(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.m = onnx.load(path)
        init = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in self.m.graph.initializer}
        self.p = torch.nn.ParameterDict()
        # The rest are buffers, so that they follow the model to a graphics chip.
        self.constants = []
        for name, v in init.items():
            learn = v.is_floating_point() and v.numel() > 1 and not name.endswith(("moving_mean", "moving_var"))
            if learn: self.p[name.replace(".", "__")] = torch.nn.Parameter(v)
            else:
                self.constants.append(name)
                self.register_buffer("c__" + name.replace(".", "__"), v)
    def forward(self, x):
        t = {
            name: getattr(self, "c__" + name.replace(".", "__"))
            for name in self.constants
        }
        t.update({k.replace("__", "."): v for k, v in self.p.items()})
        t["data"] = x
        for n in self.m.graph.node:
            i = [t.get(k) for k in n.input]
            a = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            op = n.op_type
            if op == "Sub": y = i[0] - i[1]
            elif op == "Mul": y = i[0] * i[1]
            elif op == "Conv":
                pads = a.get("pads", [0, 0, 0, 0])
                y = F.conv2d(i[0], i[1], i[2] if len(i) > 2 else None, a.get("strides", [1, 1]), pads[:2], a.get("dilations", [1, 1]), a.get("group", 1))
            elif op == "BatchNormalization":
                y = F.batch_norm(i[0], i[3], i[4], i[1], i[2], False, 0.0, a.get("epsilon", 1e-5))
            elif op == "PRelu":
                g = i[1].reshape(1, -1, *([1] * (i[0].dim() - 2)))
                y = torch.where(i[0] >= 0, i[0], i[0] * g)
            elif op == "Dropout": y = i[0]
            elif op == "Flatten": y = i[0].flatten(1)
            elif op == "Gemm":
                y = i[0] @ (i[1].T if a.get("transB") else i[1])
                y = y * a.get("alpha", 1.0) + i[2] * a.get("beta", 1.0)
            else: raise ValueError(op)
            t[n.output[0]] = y
        return t[self.m.graph.output[0].name]

    def freeze_below(self, first):
        """Learns only from block [first] on. Returns what is learned."""
        learned = []
        for name, weight in self.p.items():
            block = int(name.split("_")[1]) if name.startswith("conv_") else 99
            weight.requires_grad_(block >= first)
            if block >= first:
                learned.append(weight)
        return learned

    def save(self, path):
        model = onnx.ModelProto()
        model.CopyFrom(self.m)
        for tensor in model.graph.initializer:
            key = tensor.name.replace(".", "__")
            if key in self.p:
                value = self.p[key].detach().cpu().numpy()
                tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
        onnx.save(model, path)
