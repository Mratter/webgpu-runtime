"""Compare the Rust CLI with ONNX Runtime CPU on identical deterministic tensors."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "scripts/models.json").read_text())
ATOL, RTOL = 1e-4, 1e-4


def inputs_for(name, session):
    rng = np.random.default_rng(42)
    feed = {}
    for value in session.get_inputs():
        if name == "resnet50":
            x = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
        elif name == "monodiffuse":
            x = {
                "image": rng.standard_normal((1, 1, 28, 28), dtype=np.float32),
                "label": np.array([3], np.int64),
                "timestep": np.array([500], np.int64),
            }[value.name]
        elif value.name == "input_features":
            x = rng.standard_normal((1, 80, 3000), dtype=np.float32)
        elif value.name == "input_ids":
            x = np.array(
                [[50258, 50259, 50359]]
                if name == "whisper-tiny"
                else [[15496, 11, 616]],
                dtype=np.int64,
            )
        elif value.name == "attention_mask":
            x = np.ones((1, 3), dtype=np.int64)
        elif value.name == "position_ids":
            x = np.arange(3, dtype=np.int64)[None, :]
        elif value.name.startswith("past_key_values"):
            x = np.zeros((1, 12, 0, 64), dtype=np.float32)
        elif value.name == "encoder_hidden_states":
            x = rng.standard_normal((1, 1500, 384), dtype=np.float32)
        else:
            raise ValueError(f"Missing input recipe for {value.name} {value.shape}")
        feed[value.name] = x
    return feed


def compare(key, backend):
    model = ROOT / "data/models" / key
    with model.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != PINS[key]["sha256"]:
        raise ValueError(f"Model hash mismatch for {key}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    feed = inputs_for(model.parent.name, session)
    expected = session.run(None, feed)
    names = [o.name for o in session.get_outputs()]
    del session
    work = ROOT / "data/model-runs" / model.parent.name / model.stem
    work.mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(feed.values()):
        (work / f"input_{i}.pb").write_bytes(
            numpy_helper.from_array(x).SerializeToString()
        )
    for i, ref in enumerate(expected):
        (work / f"expected_{i}.pb").write_bytes(
            numpy_helper.from_array(ref).SerializeToString()
        )
    out = work / backend
    cli = ROOT / "target/release/infer.exe"
    run = subprocess.run(
        [cli, backend, model, work, out], capture_output=True, text=True
    )
    result = dict(
        model=key,
        sha256=digest,
        backend=backend,
        oracle=ort.__version__,
        inputs={k: list(v.shape) for k, v in feed.items()},
        atol=ATOL,
        rtol=RTOL,
    )
    if run.returncode:
        return dict(result, passed=False, reason=run.stderr.strip())
    result.update(json.loads(run.stdout))
    result["outputs"] = []
    for i, (name, ref) in enumerate(zip(names, expected, strict=True)):
        actual = numpy_helper.to_array(onnx.load_tensor(out / f"output_{i}.pb"))
        same = actual.shape == ref.shape and actual.dtype == ref.dtype
        diff = np.abs(actual.astype(np.float64) - ref) if same else None
        result["outputs"].append(
            dict(
                name=name,
                shape=list(ref.shape),
                max_abs=float(diff.max(initial=0)) if same else None,
                passed=bool(same and np.allclose(actual, ref, atol=ATOL, rtol=RTOL)),
            )
        )
    return dict(result, passed=all(o["passed"] for o in result["outputs"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted({k.split("/")[0] for k in PINS}))
    parser.add_argument("backend", choices=["cpu", "webgpu"])
    args = parser.parse_args()
    records = []
    for key, pin in PINS.items():
        if key.startswith(args.name + "/"):
            try:
                records.append(compare(key, args.backend))
            except Exception as exc:
                records.append(
                    dict(
                        model=key,
                        backend=args.backend,
                        sha256=pin["sha256"],
                        passed=False,
                        reason=str(exc),
                    )
                )
    path = ROOT / "results" / f"{args.name}-{args.backend}.json"
    path.write_text(json.dumps(records, indent=2) + "\n")
    print(path, [r["passed"] for r in records])
    raise SystemExit(int(any(not r["passed"] for r in records)))
