"""Disable one compiler pass at a time on each pinned graph and check every output."""
import json
from pathlib import Path
from statistics import median

from benchmark import ROOT, PINS, ATOL, RTOL, REPEAT, WARMUPS, native, prepare

records = []
variants = ["all", "no-fusion", "hold-buffers"]
for index, key in enumerate(PINS):
    folder = ROOT / "data/bench" / Path(key).with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    meta = prepare(key, folder)
    for offset in range(len(variants)):
        variant = variants[(index + offset) % len(variants)]
        try:
            result = native(key, folder, meta, "runtime-native", variant)
            result["median_ms"] = median(result["milliseconds"])
        except Exception as exc:
            result = dict(passed=False, reason=str(exc))
        result.update(model=key, sha256=PINS[key]["sha256"], variant=variant,
                      warmups=WARMUPS, repeats=REPEAT, atol=ATOL, rtol=RTOL)
        records.append(result)
        print(key, variant, result["passed"], result.get("median_ms"), flush=True)
(ROOT / "results/model-passes.json").write_text(json.dumps(records, indent=2) + "\n")
raise SystemExit(int(not all(r["passed"] for r in records)))
