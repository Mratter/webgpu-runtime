"""Repeat a native comparison in fresh processes and keep each trial separately."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from benchmark import ROOT, PINS, native, prepare, WARMUPS, REPEAT

parser = argparse.ArgumentParser()
parser.add_argument("key", choices=PINS)
parser.add_argument("--backend", choices=["runtime-native", "pytorch-cuda"])
args = parser.parse_args()
if args.backend:
    folder = ROOT / "data/bench" / Path(args.key).with_suffix("")
    meta = prepare(args.key, folder)
    result = native(args.key, folder, meta, args.backend)
    print(json.dumps(result))
else:
    import os

    cuda = os.environ.get(
        "TENSOR_CUDA_PYTHON", ROOT / "data/cuda-env/Scripts/python.exe"
    )
    engines = [("runtime-native", sys.executable), ("pytorch-cuda", cuda)]
    primary = {}
    for backend, _ in engines:
        records = json.loads((ROOT / "results" / f"speed-{backend}.json").read_text())
        primary[backend] = next(r for r in records if r["model"] == args.key)
    trials = []
    for order in (engines, engines[::-1]):
        for backend, python in order:
            output = subprocess.check_output(
                [python, __file__, args.key, "--backend", backend], text=True
            )
            row = json.loads(output)
            trials.append(
                dict(backend=backend, median_ms=median(row["milliseconds"]), **row)
            )
    record = dict(
        model=args.key,
        sha256=PINS[args.key]["sha256"],
        warmups=WARMUPS,
        repeats=REPEAT,
        primary=primary,
        trials=trials,
    )
    (ROOT / "results" / f"repeat-{args.key.split('/')[0]}.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    raise SystemExit(int(not all(r["passed"] for r in trials)))
