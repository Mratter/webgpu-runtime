"""Download the pinned ONNX files into data/models."""
from pathlib import Path
import json
import subprocess
import sys
from fetch import ROOT, digest


def fetch_models(names):
    pins = json.loads((ROOT / "scripts/models.json").read_text())
    pins.update(json.loads((ROOT / "scripts/tokenizers.json").read_text()))
    for key, pin in pins.items():
        if names and key.split("/")[0] not in names:
            continue
        dest = ROOT / "data/models" / key
        if dest.exists() and digest(dest) == pin["sha256"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        if not part.exists() or digest(part) != pin["sha256"]:
            command = ["curl", "--fail", "--location", "--silent", "--show-error",
                       "--retry", "3", "--continue-at", "-", "--output", str(part), pin["url"]]
            subprocess.run(command, check=True)
        if digest(part) != pin["sha256"]:
            raise ValueError(f"Model SHA-256 differs for {key}. Inspect {part} before retrying.")
        part.replace(dest)
        print(key, flush=True)


if __name__ == "__main__":
    fetch_models(sys.argv[1:])
