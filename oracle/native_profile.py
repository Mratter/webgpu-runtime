"""Profile a warmed inference session on the benchmark inputs, with all outputs checked."""

import argparse
import json
from pathlib import Path
from benchmark import ROOT, PINS, prepare, native

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
args = parser.parse_args()
rows = []
for key in PINS:
    folder = ROOT / "data/bench" / Path(key).with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    meta = prepare(key, folder)
    row = native(key, folder, meta, "runtime-native", "profile")
    rows.append(dict(model=key, sha256=PINS[key]["sha256"], **row))
    print(key, row["passed"], flush=True)
args.output.write_text(json.dumps(rows, indent=2) + "\n")
raise SystemExit(int(not all(r["passed"] for r in rows)))
