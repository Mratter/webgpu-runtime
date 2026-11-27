"""Time the same pinned files and inputs. Check every output outside the timed region."""

import argparse
from functools import partial
import hashlib
from local_server import serving
import json
from pathlib import Path
import re
import platform
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from models import ROOT, PINS, ATOL, RTOL, inputs_for

sys.path.insert(0, str(ROOT / "scripts"))
from serve_web import WebHandler

WARMUPS = 3
REPEAT = 9


def prepare(key, folder):
    model = ROOT / "data/models" / key
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PINS[key]["sha256"]:
            raise ValueError("model hash")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    feed = inputs_for(model.parent.name, session)
    refs = session.run(None, feed)
    meta = {"inputs": [], "outputs": []}
    for which, items in (
        ("inputs", feed.items()),
        ("outputs", zip([o.name for o in session.get_outputs()], refs, strict=True)),
    ):
        for i, (name, v) in enumerate(items):
            prefix = "input" if which == "inputs" else "expected"
            v.tofile(folder / f"{prefix}_{i}.bin")
            if which == "inputs":
                (folder / f"input_{i}.pb").write_bytes(
                    onnx.numpy_helper.from_array(v).SerializeToString()
                )
            meta[which].append(dict(name=name, shape=list(v.shape), dtype=str(v.dtype)))
    return meta


def arrays(meta, folder, prefix):
    return [
        np.fromfile(folder / f"{prefix}_{i}.bin", dtype=v["dtype"]).reshape(v["shape"])
        for i, v in enumerate(meta)
    ]


class BenchHandler(WebHandler):
    def __init__(self, *args, fixtures, **kwargs):
        self.fixtures = fixtures
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        route = path.split("?")[0]
        if route == "/benchmark.html":
            return str(ROOT / "oracle/benchmark.html")
        if re.fullmatch(r"/fixture/(?:input|expected)_\d+\.(?:bin|pb)", route):
            return str(self.fixtures / route.split("/")[-1])
        if re.fullmatch(r"/ort/[\w.-]+\.(?:mjs|wasm)", route):
            return str(
                ROOT
                / "data/browser-oracle/node_modules/onnxruntime-web/dist"
                / route.split("/")[-1]
            )
        return super().translate_path(path)

    def log_message(self, *args):
        pass


def browser(key, folder, meta, backend):
    from playwright.sync_api import sync_playwright

    with (
        serving(partial(BenchHandler, fixtures=folder)) as server,
        sync_playwright() as pw,
    ):
        edge = pw.chromium.launch(channel="msedge", headless=True)
        try:
            page = edge.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/benchmark.html")
            page.wait_for_function("typeof window.measure==='function'")
            result = page.evaluate(
                "args=>window.measure(args)",
                dict(key=key, backend=backend, meta=meta, repeat=REPEAT, warmups=WARMUPS),
            )
            result["browser"] = edge.version
            return result
        finally:
            edge.close()


def validate(actual, expected, meta):
    result = []
    for x, y, spec in zip(actual, expected, meta, strict=True):
        same = x.shape == y.shape and x.dtype == y.dtype
        result.append(
            dict(
                name=spec["name"],
                max_abs=float(np.max(np.abs(x - y), initial=0)) if same else None,
                passed=bool(same and np.allclose(x, y, atol=ATOL, rtol=RTOL)),
            )
        )
    return result


def native(key, folder, meta, backend, variant=None):
    model = ROOT / "data/models" / key
    if backend == "runtime-native":
        out = folder / "run"
        report = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/infer.exe",
                    "webgpu",
                    model,
                    folder,
                    out,
                    # infer already discards its first warmup internally.
                    str(REPEAT + WARMUPS - 1),
                    *([variant] if variant else []),
                ],
                text=True,
            )
        )
        actual = [
            onnx.numpy_helper.to_array(onnx.load_tensor(out / f"output_{i}.pb"))
            for i in range(len(meta["outputs"]))
        ]
        result = dict(
            milliseconds=[1000 * t for t in report["samples_seconds"][WARMUPS - 1:]],
            adapter=report["adapter"],
        )
        if variant:
            result.update(report["graph_profile"])
    else:
        import torch
        from torch_graph import TorchGraph

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA unavailable")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        module = TorchGraph(onnx.load(model)).eval().cuda()
        host = tuple(
            torch.from_numpy(v) for v in arrays(meta["inputs"], folder, "input")
        )
        with torch.inference_mode():
            traced = torch.jit.trace(
                module, tuple(x.cuda() for x in host), check_trace=False, strict=False
            )
            samples = []
            for i in range(REPEAT + WARMUPS):
                torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = traced(*(x.cuda() for x in host))
                actual = [v.cpu().numpy() for v in outputs]
                torch.cuda.synchronize()
                if i >= WARMUPS:
                    samples.append((time.perf_counter() - start) * 1000)
        result = dict(
            milliseconds=samples,
            adapter=torch.cuda.get_device_name(),
            version=torch.__version__,
        )
    result["outputs"] = validate(
        actual, arrays(meta["outputs"], folder, "expected"), meta["outputs"]
    )
    result["passed"] = all(o["passed"] for o in result["outputs"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "backend", choices=["runtime", "ort-webgpu", "runtime-native", "pytorch-cuda"]
    )
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    unknown = set(args.names) - {k.split("/")[0] for k in PINS}
    if unknown:
        parser.error("unknown model: " + ", ".join(sorted(unknown)))
    machine = {
        "os": platform.system(),
        "os_version": platform.version(),
        "cpu": platform.processor(),
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        driver = subprocess.run(
            [
                smi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        if driver.returncode == 0:
            machine["nvidia_devices"] = driver.stdout.strip().splitlines()
    records = []
    dest = ROOT / "results" / f"speed-{args.backend}.json"
    if dest.exists():
        records = json.loads(dest.read_text())
    for key in PINS:
        if args.names and key.split("/")[0] not in args.names:
            continue
        folder = ROOT / "data/bench" / Path(key).with_suffix("")
        folder.mkdir(parents=True, exist_ok=True)
        try:
            meta = prepare(key, folder)
            run = browser if args.backend in ("runtime", "ort-webgpu") else native
            result = run(key, folder, meta, args.backend)
            if len(result["milliseconds"]) != REPEAT:
                raise ValueError("incorrect number of timed samples")
            result["median_ms"] = statistics.median(result["milliseconds"])
        except Exception as e:
            result = dict(passed=False, reason=str(e))
        result.update(
            model=key,
            sha256=PINS[key]["sha256"],
            machine=machine,
            warmups=WARMUPS,
            repeats=REPEAT,
            backend=args.backend,
            atol=ATOL,
            rtol=RTOL,
        )
        records = [r for r in records if r["model"] != key] + [result]
        dest.write_text(json.dumps(records, indent=2) + "\n")
        print(
            key,
            result.get("median_ms"),
            result["passed"],
            result.get("reason", "")[:200],
            flush=True,
        )
    return all(r["passed"] for r in records)


if __name__ == "__main__":
    raise SystemExit(int(not main()))
