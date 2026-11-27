"""Materialize only the official node fixtures. Verify cached files on every run."""
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
from urllib.request import urlopen
import shutil

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "scripts/onnx.json").read_text())
TAG = PIN["tag"]
VENDOR = ROOT / "vendor"
ARCHIVE = VENDOR / f"onnx-{TAG}.tar.gz"
SUITE = VENDOR / f"node-{TAG}"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fetch():
    VENDOR.mkdir(exist_ok=True)
    if not ARCHIVE.exists() or digest(ARCHIVE) != PIN["sha256"]:
        url = f"https://codeload.github.com/onnx/onnx/tar.gz/refs/tags/{TAG}"
        with tempfile.TemporaryDirectory(dir=VENDOR) as tmp:
            download = Path(tmp) / "archive"
            with urlopen(url, timeout=120) as src, download.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(download) != PIN["sha256"]:
                raise ValueError("ONNX archive SHA-256 differs from pin")
            os.replace(download, ARCHIVE)

    prefix = f"onnx-{TAG[1:]}/onnx/backend/test/data/node/"
    seen = set()
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            path = SUITE / member.name[len(prefix):]
            if not path.resolve().is_relative_to(SUITE.resolve()):
                raise ValueError(f"Invalid member path: {member.name}")
            seen.add(path)
            content = tar.extractfile(member).read()
            if path.exists() and path.read_bytes() == content:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    if not seen or set(p for p in SUITE.rglob("*") if p.is_file()) != seen:
        raise ValueError(f"Unexpected fixture inventory in {SUITE}")
    print(f"Verified {len(seen)} files from {TAG}")


if __name__ == "__main__":
    fetch()
