"""Compare the bicubic GridSample fixture with the ONNX reference evaluator."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "vendor/node-v1.18.0/test_gridsample_bicubic"


def load(path):
    return numpy_helper.to_array(onnx.load_tensor(path))


model = onnx.load(CASE / "model.onnx")
data = CASE / "test_data_set_0"
inputs = [load(data / f"input_{i}.pb") for i in range(2)]
fixture = load(data / "output_0.pb")
names = [i.name for i in model.graph.input]
reference = ReferenceEvaluator(model).run(None, dict(zip(names, inputs)))[0]
record = dict(
    case=CASE.name,
    onnx=onnx.__version__,
    fixture=fixture.ravel().tolist(),
    reference=reference.ravel().tolist(),
    largest_difference=float(np.abs(fixture.astype(np.float64) - reference).max()),
    fixture_equals_reference_rounded_to_4_decimals=bool(
        np.array_equal(fixture, np.round(reference, 4).astype(fixture.dtype))
    ),
)
out = ROOT / "results/gridsample-bicubic.json"
out.write_text(json.dumps(record, indent=2) + "\n")
print(out, record["largest_difference"], record["fixture_equals_reference_rounded_to_4_decimals"])
