"""Translate the pinned inference graphs to eager PyTorch ops for fixed-input tracing."""

import math
import numpy as np
import onnx
import torch
import torch.nn.functional as F


class TorchGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.parameters_by_name = {}
        self.nodes = []
        self.input_names = [
            i.name
            for i in model.graph.input
            if i.name not in {v.name for v in model.graph.initializer}
        ]
        self.outputs = [x.name for x in model.graph.output]
        for i, t in enumerate(model.graph.initializer):
            key = f"w{i}"
            self.register_buffer(
                key, torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
            )
            self.parameters_by_name[t.name] = key
        for n in model.graph.node:
            a = {p.name: onnx.helper.get_attribute_value(p) for p in n.attribute}
            if n.op_type == "Constant":
                key = f"k{len(self.nodes)}"
                if "value" in a:
                    v = onnx.numpy_helper.to_array(a["value"]).copy()
                else:
                    v = np.asarray(next(iter(a.values())))
                self.register_buffer(key, torch.from_numpy(v))
                a = {"key": key}
            self.nodes.append((n.op_type, tuple(n.input), tuple(n.output), a))

    def forward(self, *inputs):
        env = {k: getattr(self, v) for k, v in self.parameters_by_name.items()}
        env.update(zip(self.input_names, inputs))
        uses = {}
        for _, keys, _, _ in self.nodes:
            for k in keys:
                uses[k] = uses.get(k, 0) + 1
        for k in self.outputs:
            uses[k] = uses.get(k, 0) + 1
        for op, keys, out, attrs in self.nodes:
            args = [env[k] if k else None for k in keys]
            y = self.apply_node(op, args, attrs, len(out), inputs[0].device)
            if len(out) == 1:
                env[out[0]] = y
            else:
                env.update(zip(out, y, strict=True))
            for k in keys:
                uses[k] -= 1
                if k and uses[k] == 0:
                    env.pop(k, None)
        return tuple(env[k] for k in self.outputs)

    def apply_node(self, op, a, p, count, device):
        x = a[0] if a else None
        shape = lambda t: tuple(int(d) for d in t.shape)
        vector = lambda t: tuple(int(v) for v in t.reshape(-1).tolist())
        if op == "Constant":
            return getattr(self, p["key"])
        if op == "Identity":
            return x
        if op == "MatMul":
            return torch.matmul(x, a[1])
        if op in ("Add", "Sub", "Mul", "Div", "Pow"):
            return {
                "Add": torch.add,
                "Sub": torch.sub,
                "Mul": torch.mul,
                "Div": torch.div,
                "Pow": torch.pow,
            }[op](x, a[1])
        if op in ("Sin", "Cos", "Sqrt", "Relu", "Erf", "Tanh", "Sigmoid"):
            return {
                "Sin": torch.sin,
                "Cos": torch.cos,
                "Sqrt": torch.sqrt,
                "Relu": torch.relu,
                "Erf": torch.erf,
                "Tanh": torch.tanh,
                "Sigmoid": torch.sigmoid,
            }[op](x)
        if op == "Gemm":
            a0 = x.T if p.get("transA") else x
            b = a[1].T if p.get("transB") else a[1]
            return (
                torch.addmm(
                    a[2], a0, b, beta=p.get("beta", 1.0), alpha=p.get("alpha", 1.0)
                )
                if len(a) > 2
                else a0 @ b * p.get("alpha", 1.0)
            )
        if op == "Conv":
            rank = x.ndim - 2
            pads = p.get("pads", [0] * 2 * rank)
            if list(pads[:rank]) != list(pads[rank:]):
                raise ValueError("asymmetric conv padding")
            return (F.conv1d, F.conv2d, F.conv3d)[rank - 1](
                x,
                a[1],
                a[2] if len(a) > 2 else None,
                tuple(p.get("strides", [1] * rank)),
                tuple(pads[:rank]),
                tuple(p.get("dilations", [1] * rank)),
                p.get("group", 1),
            )
        if op == "BatchNormalization":
            return F.batch_norm(
                x, a[3], a[4], a[1], a[2], training=False, eps=p.get("epsilon", 1e-5)
            )
        if op == "InstanceNormalization":
            return F.instance_norm(
                x, weight=a[1], bias=a[2], eps=p.get("epsilon", 1e-5)
            )
        if op in ("MaxPool", "AveragePool"):
            rank = x.ndim - 2
            pad = tuple(p.get("pads", [0] * 2 * rank)[:rank])
            k = tuple(p["kernel_shape"])
            s = tuple(p.get("strides", [1] * rank))
            if op == "MaxPool":
                return F.max_pool2d(
                    x,
                    k,
                    s,
                    pad,
                    tuple(p.get("dilations", [1] * rank)),
                    bool(p.get("ceil_mode", 0)),
                )
            return F.avg_pool2d(
                x,
                k,
                s,
                pad,
                bool(p.get("ceil_mode", 0)),
                bool(p.get("count_include_pad", 0)),
            )
        if op == "GlobalAveragePool":
            return x.mean(tuple(range(2, x.ndim)), keepdim=True)
        if op == "Flatten":
            d = p.get("axis", 1)
            return x.reshape(math.prod(shape(x)[:d]), math.prod(shape(x)[d:]))
        if op == "Reshape":
            dims = vector(a[1])
            if not p.get("allowzero"):
                dims = tuple(shape(x)[i] if d == 0 else d for i, d in enumerate(dims))
            return x.reshape(dims)
        if op == "Transpose":
            return x.permute(tuple(p.get("perm", reversed(range(x.ndim)))))
        if op == "Shape":
            return torch.tensor(
                shape(x)[p.get("start", 0) : p.get("end")],
                device=device,
                dtype=torch.int64,
            )
        if op == "Gather":
            d = p.get("axis", 0) % x.ndim
            ids = a[1].long()
            return torch.index_select(
                x, d, ids.reshape(-1).remainder(x.shape[d])
            ).reshape(shape(x)[:d] + shape(ids) + shape(x)[d + 1 :])
        if op == "Concat":
            return torch.cat(a, dim=p["axis"])
        if op in ("Squeeze", "Unsqueeze"):
            axes = vector(a[1]) if len(a) > 1 else p.get("axes")
            if axes is None:
                return torch.squeeze(x)
            if op == "Squeeze":
                return x.squeeze(tuple(axes))
            for d in sorted(j % (x.ndim + len(axes)) for j in axes):
                x = x.unsqueeze(d)
            return x
        if op == "Split":
            d = p.get("axis", 0)
            sizes = vector(a[1]) if len(a) > 1 else p.get("split")
            return (
                torch.split(x, sizes, dim=d)
                if sizes is not None
                else torch.chunk(x, count, dim=d)
            )
        if op == "Softmax":
            return torch.softmax(x, dim=p.get("axis", -1))
        if op == "ReduceMean":
            return x.mean(dim=tuple(p["axes"]), keepdim=bool(p.get("keepdims", 1)))
        if op == "Where":
            return torch.where(x, a[1], a[2])
        if op == "Equal":
            return torch.eq(x, a[1])
        if op == "Less":
            return torch.lt(x, a[1])
        if op == "Cast":
            return x.to(
                {1: torch.float32, 6: torch.int32, 7: torch.int64, 9: torch.bool}[
                    p["to"]
                ]
            )
        if op == "Expand":
            return x.expand(torch.broadcast_shapes(x.shape, vector(a[1])))
        if op == "ConstantOfShape":
            proto = p.get("value")
            v = (
                onnx.numpy_helper.to_array(proto).reshape(-1)[0]
                if proto
                else np.float32(0)
            )
            return torch.full(
                vector(x),
                v.item(),
                device=device,
                dtype=torch.from_numpy(np.asarray(v)).dtype,
            )
        if op == "Range":
            return torch.arange(
                x.item(), a[1].item(), a[2].item(), dtype=x.dtype, device=device
            )
        if op == "Slice":
            slices = [slice(None)] * x.ndim
            for d, b, e, s in zip(
                vector(a[3])
                if len(a) > 3 and a[3] is not None
                else range(len(vector(a[1]))),
                vector(a[1]),
                vector(a[2]),
                vector(a[4]) if len(a) > 4 else [1] * len(vector(a[1])),
                strict=True,
            ):
                slices[d] = slice(b, e, s)
            return x[tuple(slices)]
        if op == "Resize":
            return F.interpolate(x, size=vector(a[3])[2:], mode="nearest")
        raise ValueError(op)
