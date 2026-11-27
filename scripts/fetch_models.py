"""Download the pinned ONNX files into data/models."""

from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from http.client import HTTPException
import json
import subprocess
import sys
from fetch import ROOT, digest


def ranged_download(pin, part):
    """Retry validated byte ranges when a CDN closes a long transfer early."""
    size = pin["bytes"]
    chunk = 8 << 20
    with part.open("wb") as out:
        out.truncate(size)

    def fetch_range(start):
        end = min(start + chunk, size) - 1
        join = "&" if "?" in pin["url"] else "?"
        request = Request(
            f"{pin['url']}{join}chunk={start}",
            headers={"Range": f"bytes={start}-{end}"},
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=90) as response, part.open("r+b") as out:
                    partial = (
                        response.status == 206
                        and response.headers.get("Content-Range")
                        == f"bytes {start}-{end}/{size}"
                    )
                    entire = response.status == 200 and start == 0 and end + 1 == size
                    if not (partial or entire):
                        raise ValueError("Server returned a different byte range")
                    out.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        block = response.read(min(remaining, 1 << 18))
                        if not block:
                            raise ValueError("Incomplete byte range")
                        out.write(block)
                        remaining -= len(block)
                    if response.read(1):
                        raise ValueError("Oversized byte range")
                return
            except (OSError, ValueError, HTTPException):
                if attempt == 3:
                    raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch_range, range(0, size, chunk)))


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
            command = [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "30",
                "--speed-time",
                "60",
                "--speed-limit",
                "1024",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(part),
                pin["url"],
            ]
            downloaded = subprocess.run(command).returncode == 0
            if not downloaded or digest(part) != pin["sha256"]:
                ranged_download(pin, part)
        if digest(part) != pin["sha256"]:
            raise ValueError(
                f"Model SHA-256 differs for {key}. Inspect {part} before retrying."
            )
        part.replace(dest)
        print(key, flush=True)


if __name__ == "__main__":
    fetch_models(sys.argv[1:])
