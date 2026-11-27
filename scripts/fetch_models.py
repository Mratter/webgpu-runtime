"""Download the pinned ONNX files into data/models."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
from urllib.request import urlopen
from fetch import ROOT, digest


def fetch_models(names):
    pins = json.loads((ROOT / "scripts/models.json").read_text())
    for key, pin in pins.items():
        if names and key.split("/")[0] not in names:
            continue
        dest = ROOT / "data/models" / key
        if dest.exists() and digest(dest) == pin["sha256"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            part = Path(temp) / "download"
            with urlopen(pin["url"], timeout=120) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if digest(part) != pin["sha256"]:
                raise ValueError(f"Model SHA-256 differs for {key}")
            part.replace(dest)
        print(key, flush=True)


if __name__ == "__main__":
    fetch_models(sys.argv[1:])
