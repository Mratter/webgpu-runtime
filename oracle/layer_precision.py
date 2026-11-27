"""Recompute a saved LayerNormalization probe at two precisions, preserving its input bytes."""

from pathlib import Path
import json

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
(ROOT / "results/layer-precision.json").write_text(json.dumps(record, indent=2) + "\n")
print(record["case"], {k: v[16] for k, v in runs.items()})
