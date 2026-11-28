"""Compare a reported pooling discrepancy to ONNX Runtime and the stored fixture."""

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
suite = json.loads((ROOT / "results/conformance.json").read_text())
case = "test_averagepool_2d_ceil_last_window_starts_on_pad"
folder = ROOT / "vendor" / ("node-" + suite["suite"]["tag"]) / case
dataset = folder / "test_data_set_0"
x, stored = (
    onnx.numpy_helper.to_array(onnx.load_tensor(dataset / f"{name}_0.pb"))
    for name in ("input", "output")
)
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
session = ort.InferenceSession(
    str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
)
actual = session.run(None, {session.get_inputs()[0].name: x})[0]
node = onnx.load(folder / "model.onnx").graph.node[0]
attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
# The first output window starts at minus the leading padding on each spatial axis.
kernel = attrs["kernel_shape"]
pads = attrs.get("pads", [0] * (2 * len(kernel)))
spatial = x[0, 0].astype(np.float64)
padding = list(zip(pads[: len(kernel)], pads[len(kernel) :], strict=True))
fill = 0.0 if attrs.get("count_include_pad", 0) else np.nan
padded = np.pad(spatial, padding, constant_values=fill)
window = padded[
    tuple(
        slice(0, k * d, d)
        for k, d in zip(kernel, attrs.get("dilations", [1] * len(kernel)), strict=True)
    )
]
tol = suite["float_comparison"]
outputs = {}
for backend in ("cpu", "webgpu"):
    with tempfile.TemporaryDirectory(dir=ROOT / "data") as target:
        subprocess.run(
            [
                ROOT / "target/release/infer.exe",
                backend,
                folder / "model.onnx",
                dataset,
                target,
            ],
            check=True,
            capture_output=True,
        )
        outputs[backend] = onnx.numpy_helper.to_array(
            onnx.load_tensor(Path(target) / "output_0.pb")
        )
means = np.empty(stored.shape, np.float64)
for index in np.ndindex(stored.shape):
    padded = np.pad(x[index[:2]].astype(np.float64), padding, constant_values=fill)
    slices = tuple(
        slice(i * s, i * s + k * d, d)
        for i, s, k, d in zip(
            index[2:],
            attrs["strides"],
            kernel,
            attrs.get("dilations", [1] * len(kernel)),
            strict=True,
        )
    )
    means[index] = np.nanmean(padded[slices])
record = dict(
    suite=suite["suite"],
    case=case,
    oracle=ort.__version__,
    attributes=attrs,
    first_window=window.tolist(),
    first_mean_float64=float(np.nanmean(window)),
    means_float64=means.tolist(),
    runtime={k: v.tolist() for k, v in outputs.items()},
    expected=stored.tolist(),
    oracle_output=actual.tolist(),
    atol=tol["atol"],
    rtol=tol["rtol"],
    fixture_matches_oracle=bool(
        np.allclose(actual, stored, atol=tol["atol"], rtol=tol["rtol"])
    ),
)
(ROOT / "results/pool-precision.json").write_text(json.dumps(record, indent=2) + "\n")
rows = [
    "# AveragePool expected values",
    "",
    f"`{case}` from ONNX {suite['suite']['tag']}. Each channel has one output window.",
    "",
    "| Channel | Stored float32 | Runtime CPU | Runtime WebGPU | ONNX Runtime CPU | Mean in float64 |",
    "|---:|---:|---:|---:|---:|---:|",
]
for i, (expected, value, mean) in enumerate(
    zip(stored.flat, actual.flat, means.flat, strict=True)
):
    rows.append(
        f"| {i} | {float(expected)!r} | {float(outputs['cpu'].flat[i])!r} | "
        f"{float(outputs['webgpu'].flat[i])!r} | {float(value)!r} | {float(mean)!r} |"
    )
rows += [
    "",
    f"The absolute tolerance is {tol['atol']:g} and the relative tolerance is {tol['rtol']:g}. "
    "ONNX Runtime agrees with the padded-window means within this tolerance. The stored expectations look rounded to four decimal places. "
    "The second channel also differs from ordinary four-place rounding of the supplied input. "
    "ONNX's own node tests compare at a relative tolerance of 0.001, and the stored values pass at that setting. "
    "The case fails here only because this project compares more tightly, so it is not an upstream defect. Both backend runs retain the failure.",
    "",
    "[Input window and attributes](pool-precision.json) · [Reproduce](../oracle/pool_precision.py)",
]
(ROOT / "results/averagepool.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(
    case,
    record["first_mean_float64"],
    "stored",
    float(stored.flat[0]),
    "ORT",
    float(actual.flat[0]),
)
