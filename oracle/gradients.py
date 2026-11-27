"""Generate deterministic vector-Jacobian products with PyTorch autograd."""

import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import onnx
from onnx import helper as h, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
EXTRA_UNARY = {
    "Acos": torch.acos,
    "Acosh": torch.acosh,
    "Asin": torch.asin,
    "Asinh": torch.asinh,
    "Atan": torch.atan,
    "Atanh": torch.atanh,
    "Cosh": torch.cosh,
    "Sinh": torch.sinh,
    "Tan": torch.tan,
    "Ceil": torch.ceil,
    "Floor": torch.floor,
    "Round": torch.round,
    "Sign": torch.sign,
    "Softsign": F.softsign,
    "Elu": F.elu,
    "LeakyRelu": F.leaky_relu,
    "HardSigmoid": lambda x: torch.clamp(0.2 * x + 0.5, 0, 1),
    "HardSwish": F.hardswish,
    "ThresholdedRelu": lambda x: F.threshold(x, 1.0, 0.0),
    "Selu": F.selu,
}


def fixture(kind, seed):
    rng = np.random.default_rng(seed)
    root = ROOT / "data/gradients" / f"{kind}-{seed:02}"
    root.mkdir(parents=True, exist_ok=True)
    tensors = {}
    nodes = []
    consts = []

    def arg(name, shape, low=0.25, high=1.75):
        t = torch.tensor(
            rng.uniform(low, high, size=shape).astype("float32"), requires_grad=True
        )
        tensors[name] = t
        return t

    def node(op, ins, out="z", **attrs):
        nodes.append(h.make_node(op, ins, [out], **attrs))

    def const(name, x):
        consts.append(nh.from_array(np.array(x), name))

    rows, cols = rng.integers(2, 7, size=2).tolist()
    if kind == "conv":
        x = arg("x", (2, 4, 7))
        w = arg("w", (6, 2, 3))
        b = arg("b", (6,))
        y = F.conv1d(x, w, b, padding=2, dilation=2, groups=2, stride=2)
        node("Conv", ["x", "w", "b"], pads=[2, 2], dilations=[2], strides=[2], group=2)
    elif kind == "CumSum":
        x = arg("x", (2,rows,cols))
        axis = -1 if seed % 2 else 1
        reverse, exclusive = bool(seed & 2), bool(seed & 4)
        z = x.flip([axis]) if reverse else x
        y = z.cumsum(axis)
        if exclusive:
            y = y - z
        if reverse:
            y = y.flip([axis])
        const("axis", np.int64(axis))
        node(kind, ["x","axis"], reverse=int(reverse),exclusive=int(exclusive))
    elif kind == "attention":
        q = arg("q", (2, rows, 3))
        k = arg("k", (2, cols, 3))
        v = arg("v", (2, cols, 4))
        y = torch.softmax(q @ k.transpose(-1, -2), dim=-1) @ v
        node("Transpose", ["k"], "kt", perm=[0, 2, 1])
        node("MatMul", ["q", "kt"], "scores")
        node("Softmax", ["scores"], "prob", axis=-1)
        node("MatMul", ["prob", "v"])
    elif kind == "matmul":
        dims = [
            ((cols,), (cols,)),
            ((2, rows, cols), (cols, 3)),
            ((cols,), (2, cols, 3)),
            ((rows, cols), (cols,)),
        ][seed % 4]
        a = arg("a", dims[0])
        b = arg("b", dims[1])
        y = a @ b
        node("MatMul", ["a", "b"])
    elif kind == "layer":
        x = arg("x", (2, rows, cols))
        w = arg("w", (cols,))
        b = arg("b", (cols,))
        y = F.layer_norm(x, (cols,), w, b, 1e-5)
        node("LayerNormalization", ["x", "w", "b"], axis=-1, epsilon=1e-5)
    elif kind == "shared":
        x = arg("x", (rows, cols))
        b = arg("b", (1, cols))
        y = x * x + x * b
        node("Mul", ["x", "x"], "square")
        node("Mul", ["x", "b"], "cross")
        node("Add", ["square", "cross"])
    elif kind in ("Add", "Sub", "Mul", "Div", "Pow"):
        a = arg("a", (rows, cols))
        b = arg("b", (cols,) if seed % 2 else (rows, 1))
        y = {
            "Add": torch.add,
            "Sub": torch.sub,
            "Mul": torch.mul,
            "Div": torch.div,
            "Pow": torch.pow,
        }[kind](a, b)
        node(kind, ["a", "b"])
    elif kind in ("ReduceMean", "ReduceSum", "ReduceSumSquare"):
        x = arg("x", (2, rows, cols))
        keep = bool(seed % 2)
        y = x.square() if kind == "ReduceSumSquare" else x
        y = (
            y.mean(dim=(0, 2), keepdim=keep)
            if kind == "ReduceMean"
            else y.sum(dim=(0, 2), keepdim=keep)
        )
        if kind == "ReduceSum":
            const("axes", np.array([0, 2], np.int64))
            node(kind, ["x", "axes"], keepdims=int(keep))
        else:
            node(kind, ["x"], axes=[0, 2], keepdims=int(keep))
    elif kind in ("MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool"):
        x = arg("x", (2, 3, rows + 2, cols + 2), -1.0, 1.0)
        if kind.startswith("Global"):
            y = (
                x.mean((2, 3), keepdim=True)
                if kind == "GlobalAveragePool"
                else x.amax((2, 3), keepdim=True)
            )
            node(kind, ["x"])
        else:
            if kind == "MaxPool":
                with torch.no_grad():
                    x[0, 0, :2, :2] = 2.0
                y = F.max_pool2d(x, 3, 2, 1, ceil_mode=bool(seed % 2))
                node(
                    kind,
                    ["x"],
                    kernel_shape=[3, 3],
                    strides=[2, 2],
                    pads=[1] * 4,
                    ceil_mode=seed % 2,
                )
            else:
                y = F.avg_pool2d(
                    x,
                    3,
                    2,
                    1,
                    ceil_mode=bool(seed % 2),
                    count_include_pad=bool(seed % 3),
                )
                node(
                    kind,
                    ["x"],
                    kernel_shape=[3, 3],
                    strides=[2, 2],
                    pads=[1] * 4,
                    ceil_mode=seed % 2,
                    count_include_pad=int(bool(seed % 3)),
                )
    elif kind in (
        "InstanceNormalization",
        "BatchNormalization",
        "batch-train",
        "RMSNormalization",
        "layer-stats",
    ):
        x = arg("x", (2, rows, cols), -0.9, 1.5)
        if kind == "RMSNormalization":
            w = arg("w", (cols,))
            y = F.rms_norm(x, (cols,), w, 1e-5)
            node(kind, ["x", "w"], axis=-1, epsilon=1e-5)
        elif kind == "layer-stats":
            w = arg("w", (cols,))
            b = arg("b", (cols,))
            mean = x.mean(-1, keepdim=True)
            inv = torch.rsqrt((x - mean).square().mean(-1, keepdim=True) + 1e-5)
            y = (x - mean) * inv * w + b + mean + inv
            nodes.append(
                h.make_node(
                    "LayerNormalization",
                    ["x", "w", "b"],
                    ["layer", "mean", "inv"],
                    axis=-1,
                    epsilon=1e-5,
                )
            )
            node("Add", ["layer", "mean"], "part")
            node("Add", ["part", "inv"])
        else:
            w = arg("w", (rows,))
            b = arg("b", (rows,))
            if kind == "InstanceNormalization":
                y = F.instance_norm(x, weight=w, bias=b, eps=1e-5)
                node(kind, ["x", "w", "b"], epsilon=1e-5)
            else:
                m = arg("m", (rows,))
                v = arg("v", (rows,))
                view = (1, rows, 1)
                if kind == "batch-train":
                    mean = x.mean((0, 2))
                    var = x.var((0, 2), unbiased=False)
                    y = (x - mean.view(view)) * torch.rsqrt(
                        var.view(view) + 1e-5
                    ) * w.view(view) + b.view(view)
                    y = y + (0.9 * m + 0.1 * mean).sum() + (0.9 * v + 0.1 * var).sum()
                    nodes.append(
                        h.make_node(
                            "BatchNormalization",
                            ["x", "w", "b", "m", "v"],
                            ["norm", "mean", "var"],
                            training_mode=1,
                            epsilon=1e-5,
                            momentum=0.9,
                        )
                    )
                    node("ReduceSum", ["mean"], "ms", keepdims=0)
                    node("ReduceSum", ["var"], "vs", keepdims=0)
                    node("Add", ["norm", "ms"], "part")
                    node("Add", ["part", "vs"])
                else:
                    y = (x - m.view(view)) * torch.rsqrt(v.view(view) + 1e-5) * w.view(
                        view
                    ) + b.view(view)
                    node(kind, ["x", "w", "b", "m", "v"], epsilon=1e-5)
    elif kind in ("SoftmaxCrossEntropyLoss", "NegativeLogLikelihoodLoss"):
        x = arg("x", (rows, cols, 3), -1.0, 1.0)
        labels = rng.integers(0, cols, size=(rows, 3), dtype=np.int64)
        labels[0, 0] = -1
        weight = rng.uniform(0.5, 2.0, size=cols).astype(np.float32)
        const("weight", weight)
        const("labels", labels)
        agg = ["mean", "sum", "none"][seed % 3]
        y = (F.cross_entropy if kind == "SoftmaxCrossEntropyLoss" else F.nll_loss)(
            x,
            torch.tensor(labels),
            weight=torch.tensor(weight),
            ignore_index=-1,
            reduction=agg,
        )
        node(kind, ["x", "labels", "weight"], ignore_index=-1, reduction=agg)
    elif kind in (
        "Identity",
        "Cast",
        "CastLike",
        "Expand",
        "Flatten",
        "Transpose",
        "Squeeze",
        "Unsqueeze",
        "legacy-softmax",
    ):
        x = arg("x", (rows, 1, cols))
        if kind == "Identity":
            y = x
            node(kind, ["x"])
        elif kind == "Cast":
            y = x
            node(kind, ["x"], to=1)
        elif kind == "CastLike":
            y = x
            const("like", np.float32(0))
            node(kind, ["x", "like"])
        elif kind == "Expand":
            y = x.expand(rows, 2, cols)
            const("shape", np.array(y.shape, np.int64))
            node(kind, ["x", "shape"])
        elif kind == "Flatten":
            y = x.flatten(1)
            node(kind, ["x"], axis=1)
        elif kind == "Transpose":
            y = x.permute(2, 0, 1)
            node(kind, ["x"], perm=[2, 0, 1])
        elif kind == "legacy-softmax":
            y = torch.softmax(x.flatten(1), dim=1).reshape(x.shape)
            node("Softmax", ["x"], axis=1)
        elif kind == "Squeeze":
            y = x.squeeze(1)
            const("axis", np.array([1], np.int64))
            node(kind, ["x", "axis"])
        else:
            y = x.unsqueeze(2)
            const("axis", np.array([2], np.int64))
            node(kind, ["x", "axis"])
    elif kind in (
        "Slice",
        "Resize",
        "Gather",
        "GatherElements",
        "Split",
        "Trilu",
        "Clip",
        "PRelu",
        "Mod",
        "Max",
        "Min",
    ):
        x = arg("x", (rows, cols), -2.0, 2.0)
        if kind == "Slice":
            y = x.flip([1])[:, ::2]
            for label, value in (
                ("start", [cols - 1]),
                ("end", [-cols - 1]),
                ("axis", [1]),
                ("step", [-2]),
            ):
                const(label, np.asarray(value, np.int64))
            node(kind, ["x", "start", "end", "axis", "step"])
        elif kind == "Resize":
            y = F.interpolate(x[None, None], size=(rows + 1, cols * 2), mode="nearest")[
                0, 0
            ]
            const("size", np.array(y.shape, np.int64))
            node(
                kind,
                ["x", "", "", "size"],
                mode="nearest",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            )
        elif kind in ("Gather", "GatherElements"):
            ids = rng.integers(
                0,
                cols,
                size=(rows, 3) if kind == "GatherElements" else (3,),
                dtype=np.int64,
            )
            const("ids", ids)
            y = (
                torch.gather(x, 1, torch.tensor(ids))
                if kind == "GatherElements"
                else x[:, ids]
            )
            node(kind, ["x", "ids"], axis=1)
        elif kind == "Split":
            const("sizes", np.array([1, cols - 1], np.int64))
            nodes.append(h.make_node(kind, ["x", "sizes"], ["left", "right"], axis=1))
            y = x[:, 1:]
            node("Identity", ["right"])
        elif kind == "Trilu":
            const("diag", np.int64(seed % 3 - 1))
            y = torch.triu(x, seed % 3 - 1)
            node(kind, ["x", "diag"], upper=1)
        elif kind == "Clip":
            lo = arg("lo", (), -0.6, -0.1)
            hi = arg("hi", (), 0.2, 0.9)
            y = torch.clamp(x, lo, hi)
            node(kind, ["x", "lo", "hi"])
        elif kind == "PRelu":
            w = arg("w", (cols,))
            y = torch.where(x > 0, x, x * w)
            node(kind, ["x", "w"])
        elif kind == "Mod":
            b = arg("b", (cols,))
            y = torch.fmod(x, b)
            node(kind, ["x", "b"], fmod=1)
        else:
            b = arg("b", (cols,), -1.0, 1.0)
            y = (torch.maximum if kind == "Max" else torch.minimum)(x, b)
            node(kind, ["x", "b"])
    elif kind == "shape-and-mask":
        x = arg("x", (rows, cols), -1.0, 1.0)
        y = torch.where(x < 0, x * x, x).reshape(x.shape)
        const("zero", np.float32(0.0))
        node("Less", ["x", "zero"], "pred")
        node("Mul", ["x", "x"], "sq")
        node("Where", ["pred", "sq", "x"], "selected")
        node("Shape", ["x"], "dims")
        node("Reshape", ["selected", "dims"])
    elif kind == "Gemm":
        ta, tb = seed % 2, seed // 2 % 2
        a = arg("a", (cols, rows) if ta else (rows, cols))
        b = arg("b", (3, cols) if tb else (cols, 3))
        c = arg("c", (3,))
        y = 0.75 * ((a.T if ta else a) @ (b.T if tb else b)) - 0.5 * c
        node(kind, ["a", "b", "c"], alpha=0.75, beta=-0.5, transA=ta, transB=tb)
    elif kind in ("Sum", "Mean", "Where", "Concat"):
        a = arg("a", (rows, cols))
        b = arg("b", (rows, cols) if kind == "Concat" else (cols,))
        if kind == "Where":
            mask = rng.normal(size=(rows, cols)) > 0
            const("mask", mask)
            y = torch.where(torch.from_numpy(mask), a, b)
            node(kind, ["mask", "a", "b"])
        elif kind == "Concat":
            y = torch.cat([a, b], dim=1)
            node(kind, ["a", "b"], axis=1)
        else:
            y = (a + b) / (2 if kind == "Mean" else 1)
            node(kind, ["a", "b"])
    elif kind == "Tile":
        x = arg("x", (rows, cols))
        y = x.repeat(2, 3)
        const("reps", np.array([2, 3], np.int64))
        node(kind, ["x", "reps"])
    elif kind.startswith("Reduce"):
        x = (
            arg("x", (rows, cols), -0.5, 1.5)
            if kind != "ReduceLogSum"
            else arg("x", (rows, cols))
        )
        keep = bool(seed % 2)
        if kind == "ReduceProd" and seed % 3:
            with torch.no_grad():
                x[0, 0] = 0
                if seed % 3 == 2:
                    x[0, 1] = 0
        fn = {
            "ReduceProd": torch.prod,
            "ReduceMax": torch.amax,
            "ReduceMin": torch.amin,
            "ReduceL1": lambda x, **kw: torch.sum(x.abs(), **kw),
            "ReduceL2": lambda x, **kw: torch.linalg.vector_norm(
                x, dim=kw["dim"], keepdim=kw["keepdim"]
            ),
            "ReduceLogSum": lambda x, **kw: torch.log(torch.sum(x, **kw)),
            "ReduceLogSumExp": torch.logsumexp,
        }[kind]
        y = fn(x, dim=1, keepdim=keep)
        node(kind, ["x"], axes=[1], keepdims=int(keep))
    elif kind in EXTRA_UNARY:
        low, high = (
            (-0.85, 0.85)
            if kind in ("Asin", "Acos", "Atanh", "Tan")
            else (1.1, 3.0)
            if kind == "Acosh"
            else (-4.0, 4.0)
        )
        x = arg("x", (rows, cols), low, high)
        y = EXTRA_UNARY[kind](x)
        node(kind, ["x"])
    elif kind == "Reshape":
        x = arg("x", (2, rows, cols))
        y = x.reshape(cols, -1)
        const("dims", np.array([cols, -1], np.int64))
        node("Reshape", ["x", "dims"])
    else:
        x = arg("x", (rows, cols))
        if kind in ("Softmax", "LogSoftmax"):
            y = (torch.softmax if kind == "Softmax" else torch.log_softmax)(x, dim=-1)
            node(kind, ["x"], axis=-1)
        else:
            fn = {
                "Sin": torch.sin,
                "Cos": torch.cos,
                "Tanh": torch.tanh,
                "Sigmoid": torch.sigmoid,
                "Relu": torch.relu,
                "Softplus": F.softplus,
                "Exp": torch.exp,
                "Log": torch.log,
                "Sqrt": torch.sqrt,
                "Erf": torch.erf,
                "Abs": torch.abs,
                "Neg": torch.neg,
                "Reciprocal": torch.reciprocal,
            }[kind]
            y = fn(x)
            node(kind, ["x"])
    probe = torch.tensor(rng.normal(size=tuple(y.shape)).astype("float32"))
    const("probe", probe.numpy())
    node("Mul", ["z", "probe"], "y")
    (y * probe).sum().backward()
    (root / "value.pb").write_bytes(
        nh.from_array((y * probe).detach().numpy()).SerializeToString()
    )

    def value(name, shape):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, list(shape))

    graph = h.make_graph(
        nodes,
        kind,
        [value(k, t.shape) for k, t in tensors.items()],
        [value("y", y.shape)],
        consts,
    )
    m = h.make_model(
        graph,
        opset_imports=[
            h.make_opsetid(
                "",
                23
                if kind == "RMSNormalization"
                else 11
                if kind == "legacy-softmax"
                else 17,
            )
        ],
    )
    onnx.checker.check_model(m)
    onnx.save(m, root / "model.onnx")
    for i, t in enumerate(tensors.values()):
        for label, v in (("input", t.detach()), ("gradient", t.grad)):
            (root / f"{label}_{i}.pb").write_bytes(
                nh.from_array(v.numpy()).SerializeToString()
            )


if __name__ == "__main__":
    kinds = "conv attention matmul layer shared Add Sub Mul Div Pow ReduceMean ReduceSum ReduceSumSquare Reshape Softmax LogSoftmax Sin Cos Tanh Sigmoid Relu Softplus Exp Log Sqrt Erf Abs Neg Reciprocal".split()
    kinds += (
        list(EXTRA_UNARY)
        + "MaxPool AveragePool GlobalAveragePool GlobalMaxPool InstanceNormalization BatchNormalization batch-train RMSNormalization layer-stats SoftmaxCrossEntropyLoss NegativeLogLikelihoodLoss Identity Cast CastLike Expand Flatten Transpose Squeeze Unsqueeze legacy-softmax shape-and-mask Gemm Sum Mean Where Concat Tile Slice Resize Gather GatherElements Split Trilu Clip PRelu Mod Max Min ReduceProd ReduceMax ReduceMin ReduceL1 ReduceL2 ReduceLogSum ReduceLogSumExp".split()
    )
    kinds.append("CumSum")
    for kind in kinds:
        for seed in range(10):
            fixture(kind, seed)
    manifest = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "seeds": list(range(10)),
        "kinds": kinds,
    }
    (ROOT / "data/gradients/manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"Wrote {len(kinds) * 10} PyTorch gradient cases")
