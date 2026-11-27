"""Reuse verified model assets. Fetch missing bytes only within an explicit transfer budget."""

import argparse
import os
from pathlib import Path
import shutil
import json
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from fetch import ROOT, digest


def from_cache(key, pin):
    root = Path(os.environ.get("HF_HOME", "E:/Flagships/_cache/hf"))
    candidates = [root / key]
    url = urlsplit(pin["url"])
    if url.hostname == "huggingface.co" and "/resolve/" in url.path:
        repo, suffix = url.path.strip("/").split("/resolve/", 1)
        for base in (root / "hub", root):
            cache = base / ("models--" + repo.replace("/", "--"))
            candidates.extend(
                [cache / "snapshots" / suffix, cache / "blobs" / pin["sha256"]]
            )
    return next(
        (
            p
            for p in candidates
            if p.is_file()
            and p.stat().st_size == pin["bytes"]
            and digest(p) == pin["sha256"]
        ),
        None,
    )


def fetch_models(names, remaining, approved_large):
    pins = json.loads((ROOT / "scripts/models.json").read_text())
    pins.update(json.loads((ROOT / "scripts/tokenizers.json").read_text()))
    unknown = set(names) - {key.split("/")[0] for key in pins}
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    for key, pin in pins.items():
        if names and key.split("/")[0] not in names:
            continue
        dest = ROOT / "data/models" / key
        if dest.is_file() and digest(dest) == pin["sha256"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        if (
            part.is_file()
            and part.stat().st_size == pin["bytes"]
            and digest(part) == pin["sha256"]
        ):
            part.replace(dest)
            continue
        source = from_cache(key, pin)
        if source:
            shutil.copyfile(source, part)
        else:
            size = pin["bytes"]
            if size > 100_000_000 and not approved_large:
                raise ValueError(
                    f"{key} is missing locally and needs owner approval for {size} bytes"
                )
            offset = (
                part.stat().st_size
                if part.is_file() and part.stat().st_size < size
                else 0
            )
            if size - offset > remaining:
                raise ValueError(
                    f"{key} needs {size - offset} uncached bytes; remaining transfer budget is {remaining}"
                )
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with urlopen(Request(pin["url"], headers=headers), timeout=90) as response:
                if response.status == 200:
                    offset = 0
                elif (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {offset}-{size - 1}/{size}"
                ):
                    raise ValueError(f"Unexpected byte range for {key}")
                if size - offset > remaining:
                    raise ValueError(
                        f"Server requires a full download of {key} ({size} bytes)"
                    )
                with part.open("ab" if offset else "wb") as out:
                    needed = size - offset
                    while needed:
                        block = response.read(min(1 << 18, needed))
                        if not block:
                            raise ValueError(
                                f"Interrupted download of {key} at {out.tell()} bytes"
                            )
                        out.write(block)
                        needed -= len(block)
                        remaining -= len(block)
        if digest(part) != pin["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {key}: {part}")
        part.replace(dest)
        print(key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument(
        "--download-budget",
        type=int,
        default=0,
        help="remaining metered bytes allocated to this invocation",
    )
    parser.add_argument(
        "--approved-large",
        action="store_true",
        help="owner has approved transfers above the project limits",
    )
    args = parser.parse_args()
    if args.download_budget < 0 or (
        args.download_budget > 300_000_000 and not args.approved_large
    ):
        parser.error("Transfer budget outside the project limits")
    fetch_models(args.names, args.download_budget, args.approved_large)
