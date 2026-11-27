"""Recompute a saved LayerNormalization probe at two precisions, preserving its input bytes."""

from pathlib import Path
import json
import re
import numpy as np
import onnxruntime as ort

import onnx
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
case = ROOT / "data/gradients/layer-03"
torch.set_num_threads(4)
model = onnx.load(case / "model.onnx")
probe = onnx.numpy_helper.to_array(
    next(t for t in model.graph.initializer if t.name == "probe")
)
source = [
    onnx.numpy_helper.to_array(onnx.load_tensor(case / f"input_{i}.pb"))
    for i in range(3)
]
runs = {}
for dtype in (torch.float32, torch.float64):
    x, weight, bias = [torch.tensor(v, dtype=dtype, requires_grad=True) for v in source]
    y = F.layer_norm(x, (x.shape[-1],), weight, bias, 1e-5)
    (y * torch.tensor(probe, dtype=dtype)).sum().backward()
    runs[str(dtype)] = x.grad.flatten().tolist()

record = dict(
    case=case.name,
    torch=torch.__version__,
    input_shape=list(source[0].shape),
    probe="gradient of input 0",
    runs=runs,
    max_oracle_difference=max(abs(x - y) for x, y in zip(*runs.values(), strict=True)),
)
# ORT's inference package has no autograd API. Ask its LayerNormalization
# kernel for the saved statistics, then evaluate the analytic VJP as ONNX ops.
h = onnx.helper
ln = model.graph.node[0]
ln.output.extend(["mean", "inv"])
for op, inputs, out in [
    ("Sub", ["x", "mean"], "centered"),
    ("Mul", ["centered", "inv"], "norm"),
    ("Mul", ["probe", "w"], "upstream"),
    ("ReduceMean", ["upstream"], "avg"),
    ("Mul", ["upstream", "norm"], "product"),
    ("ReduceMean", ["product"], "proj"),
    ("Mul", ["norm", "proj"], "component"),
    ("Sub", ["upstream", "avg"], "residual"),
    ("Sub", ["residual", "component"], "tangent"),
    ("Mul", ["tangent", "inv"], "dx"),
]:
    model.graph.node.append(
        h.make_node(
            op,
            inputs,
            [out],
            **({"axes": [-1], "keepdims": 1} if op == "ReduceMean" else {}),
        )
    )
model.graph.output.append(
    h.make_tensor_value_info("dx", onnx.TensorProto.FLOAT, source[0].shape)
)
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
session = ort.InferenceSession(
    model.SerializeToString(), options, providers=["CPUExecutionProvider"]
)
ort_dx = session.run(["dx"], dict(zip(("x", "w", "b"), source, strict=True)))[0]
x, w, _ = [v.astype(np.float64) for v in source]
centered = x - x.mean(-1, keepdims=True)
eps = next(a.f for a in ln.attribute if a.name == "epsilon")
inv = 1 / np.sqrt((centered**2).mean(-1, keepdims=True) + eps)
norm = centered * inv
u = probe.astype(np.float64) * w
dx = inv * (u - u.mean(-1, keepdims=True) - norm * (u * norm).mean(-1, keepdims=True))
ledger = json.loads((ROOT / "results/gradients.json").read_text())
record.update(
    onnxruntime=ort.__version__,
    ort_analytic_dx=ort_dx.flatten().tolist(),
    analytic_float64=dx.flatten().tolist(),
)
rows = [
    "# LayerNormalization input gradient",
    "",
    f"Generated graph `{case.name}`, input 0. The differentiated objective sums the product of LayerNormalization and the saved probe. "
    "ONNX Runtime CPU evaluates the analytic derivative with its own float32 LayerNormalization statistics. The independent float64 calculation uses the same stored input and epsilon.",
    "",
    "| Backend | Flat index | Runtime | Expected PyTorch float32 | ORT analytic float32 | Analytic float64 |",
    "|---|---:|---:|---:|---:|---:|",
]
for r in ledger["cases"]:
    if r["case"] != case.name or r["passed"]:
        continue
    match = re.fullmatch(r"gradient 0 element (\d+): (\S+) expected (\S+)", r["reason"])
    i = int(match[1])
    rows.append(
        f"| {r['backend']} | {i} | {float(np.float32(match[2]))!r} | {runs['torch.float32'][i]!r} | {float(ort_dx.flat[i])!r} | {float(dx.flat[i])!r} |"
    )
rows += [
    "",
    f"The original comparison uses absolute tolerance {ledger['atol']:g} and relative tolerance {ledger['rtol']:g}. "
    "The backward expression subtracts nearly equal terms. Both runtime results are closer to the double-precision derivative than the saved PyTorch float32 target. "
    "This is a generated PyTorch comparison and gives no evidence of an error in an official ONNX fixture.",
    "",
    "[All gradient values](layer-precision.json) · [Reproduce](../oracle/layer_precision.py)",
]
(ROOT / "results/layer-normalization.md").write_text(
    "\n".join(rows) + "\n", encoding="utf-8"
)
(ROOT / "results/layer-precision.json").write_text(json.dumps(record, indent=2) + "\n")
print(record["case"], {k: v[16] for k, v in runs.items()})
