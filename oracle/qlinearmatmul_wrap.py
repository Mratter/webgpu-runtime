"""Show that the int8 QLinearMatMul fixtures wrap out-of-range results instead of saturating."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "vendor/node-v1.18.0"


def load(path):
    return numpy_helper.to_array(onnx.load_tensor(path))


records = []
for case in sorted(SUITE.glob("test_qlinearmatmul_*_int8_*")):
    data = case / "test_data_set_0"
    a, sa, za, b, sb, zb, sy, zy = (load(data / f"input_{i}.pb") for i in range(8))
    expected = load(data / "output_0.pb")
    product = np.matmul(a.astype(np.int64) - za, b.astype(np.int64) - zb)
    exact = np.rint(product * (sa * sb / sy).astype(np.float64)) + zy
    saturated = np.clip(exact, -128, 127).astype(np.int8)
    wrapped = exact.astype(np.int64).astype(np.int8)
    outside = np.flatnonzero((exact < -128) | (exact > 127))
    records.append(
        dict(
            case=case.name,
            elements_outside_int8=len(outside),
            first_outside=dict(
                index=int(outside[0]),
                requantized=float(exact.flat[outside[0]]),
                saturated=int(saturated.flat[outside[0]]),
                fixture=int(expected.flat[outside[0]]),
            )
            if len(outside)
            else None,
            fixture_equals_wrapped=bool(np.array_equal(expected, wrapped)),
            fixture_equals_saturated=bool(np.array_equal(expected, saturated)),
        )
    )
out = ROOT / "results/qlinearmatmul-wrap.json"
out.write_text(json.dumps(records, indent=2) + "\n")
print(out)
