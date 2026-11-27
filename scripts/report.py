"""Render the benchmark tables using only the checked-in measurements."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
platforms = [
    ("Edge", "runtime", "ort-webgpu", "ONNX Runtime Web"),
    ("Native", "runtime-native", "pytorch-cuda", "PyTorch CUDA"),
]
pins = json.loads((ROOT / "scripts/models.json").read_text())
lines = [
    "# Inference and compiler timings",
    "",
    "Times are median wall-clock milliseconds on the local GPU. A factor above one means this runtime took longer. "
    "The raw files contain every timed sample and the checks against ONNX Runtime CPU.",
    "",
]
for title, local, other, judge in platforms:
    lines += [
        f"## {title}",
        "",
        f"| Model file | Runtime ms | {judge} ms | Runtime / comparator |",
        "|---|---:|---:|---:|",
    ]
    records = []
    for backend in (local, other):
        path = RESULTS / f"speed-{backend}.json"
        records.append(
            {r["model"]: r for r in json.loads(path.read_text())}
            if path.exists()
            else {}
        )
    for key, pin in pins.items():
        pair = [table.get(key, {}) for table in records]
        for r in pair:
            if r and r["sha256"] != pin["sha256"]:
                raise ValueError(f"stale model hash for {key}")
        ms = [r["median_ms"] if r.get("passed") else None for r in pair]
        fields = [f"{v:.2f}" if v is not None else "unverified" for v in ms]
        ratio = f"{ms[0] / ms[1]:.2f}×" if all(v is not None for v in ms) else "—"
        lines.append(f"| {key} | {fields[0]} | {fields[1]} | {ratio} |")
    sources = [
        f"[{b} samples](results/speed-{b}.json)"
        for b in (local, other)
        if (RESULTS / f"speed-{b}.json").exists()
    ]
    lines += ["", " · ".join(sources), ""]
lines += ["## Optimization measurements", "",
          "Each column adds one change to the preceding build. Each stage used one warmup and three timed calls with host inputs and outputs. Cells are median milliseconds. Timings on this shared machine can vary between runs.", ""]
lines += ["Reproduce the columns with `oracle/benchmark.py runtime-native` and `oracle/benchmark.py runtime` after building the corresponding Rust and WASM revisions (`83d8854`, `ba453b9`, `dc24bef` and `666ac6e` in table order).", ""]
stages = [("baseline","Original"),("weights","Resident weights"),("planned","Buffer reuse + command batching"),("blocked-matmul","4 × 4 matrix kernel")]
for platform in ("native", "edge"):
    samples = []
    sources = []
    for stem, title in stages:
        file = f"{stem}-{platform}.json"
        records = json.loads((RESULTS / file).read_text())
        samples.append({r["model"]: r for r in records})
        sources.append(f"[{title}](results/{file})")
    lines += [f"### {platform.title()}", "", "| Graph | " + " | ".join(title for _,title in stages) + " |",
              "|---|" + "---:|" * len(stages)]
    for key, pin in pins.items():
        rows = [stage[key] for stage in samples]
        if any(r["sha256"] != pin["sha256"] for r in rows):
            raise ValueError(f"model changed across stages: {key}")
        cells = [f"{r['median_ms']:.2f}" if r["passed"] else "failed" for r in rows]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", " · ".join(sources), ""]
model_passes = RESULTS / "model-passes.json"
if model_passes.exists():
    lines += ["## Compiler passes on the model graphs", "",
              "Native medians with resident weights. Each variant starts a fresh session. The separate memory probe counts distinct live graph buffers at each instruction. It excludes free pooled buffers and driver memory.", "",
              "| Graph | All ms | Fusion off ms | Hold buffers ms | Dispatches, all / fusion off | Peak MiB, all / hold |",
              "|---|---:|---:|---:|---:|---:|"]
    variants = {(r["model"], r["variant"]): r for r in json.loads(model_passes.read_text())}
    for key in pins:
        enabled, unfused, held = (variants[key,v] for v in ("all","no-fusion","hold-buffers"))
        times = [f"{r['median_ms']:.2f}" if r["passed"] else "failed" for r in (enabled,unfused,held)]
        calls = " / ".join(str(r.get("dispatches","—")) for r in (enabled,unfused))
        peaks = " / ".join(f"{r['peak_graph_bytes']/2**20:.1f}" if r["passed"] else "—" for r in (enabled,held))
        lines.append("| " + " | ".join([key,*times,calls,peaks]) + " |")
    lines += ["", "[Samples and output errors](results/model-passes.json) · [Pass experiment](oracle/pass_effects.py)", ""]
protocol = json.loads((RESULTS / "speed-runtime-native.json").read_text())[0]
compiler = json.loads((RESULTS / "compiler.json").read_text())
lines += [
    "## Compiler passes",
    "",
    f"wgpu identified {compiler['adapter']}. "
    f"The graph has {compiler['nodes']} nodes and an input shape of {compiler['input_shape']}. "
    "Each trial rotates which variant runs first. Each output is compared elementwise with the CPU reference. Peak graph storage counts distinct live buffers, including the new output before the inputs are released. Driver scratch space, shader temporaries and staging buffers fall outside this count.",
    "",
    "| Enabled passes | Median ms | Peak graph buffers, MiB | Exact CPU match |",
    "|---|---:|---:|---|",
]
for row in compiler["results"]:
    peak = row.get("peak_graph_buffer_bytes")
    memory = f"{peak / 2**20:.2f}" if peak is not None else "unmeasured"
    lines.append(
        f"| {row['variant']} | {row['median_ms']:.3f} | {memory} | {row['exact_cpu_match']} |"
    )
lines += [
    "",
    "[Compiler samples](results/compiler.json)",
    "",
    "## Measurement boundary",
    "",
    "The model benchmark loads the pinned ONNX files and uses the seeded inputs from the model oracle. "
    "Whisper has separate encoder and decoder rows. The diffusion row is one conditional denoiser call. "
    f"The latest comparison uses {protocol['warmups']} warmups and {protocol['repeats']} timed calls with host inputs and all outputs returned to host memory. "
    "Model download, parsing, reference execution and numerical comparison sit outside the timer.",
    "",
    "Edge uses the same installed browser for both engines. The runtime takes protobuf-encoded inputs through its WASM API. "
    "ONNX Runtime Web receives typed tensors with its WebGPU execution provider selected. Provider-level timing can include host operators. "
    "Native PyTorch traces the fixed inputs through PyTorch operations and keeps weights on the GPU. "
    "Both runtimes retain inference weights after warmup. Rust also recycles intermediate storage after its last graph use. The comparison measures those public execution paths, including transfer costs.",
    "",
    "The harness times one backend at a time on a shared machine. Other workloads can affect these short samples. Each row describes this GPU, model input and program version. "
    "They do not measure throughput under load, model quality, cold start, or how long autoregressive generation takes.",
    "",
    "Queue submission, buffer lifetime and compute pipelines follow the [WebGPU specification](https://www.w3.org/TR/2026/CRD-webgpu-20261116/).",
    "",
    "The [earlier three-sample comparison](results/short-run/) retains the original readings, including the long first timed calls in PyTorch CUDA.",
    "",
    "[Native harness](oracle/benchmark.py) · [Browser harness](oracle/benchmark.html) · [PyTorch graph](oracle/torch_graph.py) · [Report generator](scripts/report.py)",
]
(ROOT / "BENCHMARKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read(name):
    return json.loads((RESULTS / name).read_text())


suite = read("conformance.json")
grads = read("gradients.json")
decisions = [
    r["passed"]
    for model in ("resnet50", "gpt2", "whisper-tiny", "monodiffuse")
    for backend in ("cpu", "webgpu")
    for r in read(f"{model}-{backend}.json")
]
steps = read("tinylm-native.json")
browser = read("browser-tinylm.json")
train = read("tinylm-pytorch.json")
by_backend = {
    b: [r for r in grads["cases"] if r["backend"] == b] for b in ("cpu", "webgpu")
}
headline = [
    "<!-- measured:start -->",
    "## Measured on the local machine",
    "",
    f"{suite['adapter']}. Suite tag {suite['suite']['tag']}.",
    "",
    "| Check | Result |",
    "|---|---|",
]
for key, title in (("cpu", "CPU"), ("webgpu", "WebGPU")):
    r = suite[key]
    headline.append(
        f"| {title} ONNX node cases | {r['passed']:,}/{r['total']:,} passed, {r['unsupported']:,} unsupported, {r['failed']:,} failed |"
    )
if "webgpu_passes_without_dispatch" in suite:
    headline.append(
        f"| WebGPU passes without a compute dispatch | {suite['webgpu_passes_without_dispatch']} |"
    )
headline.append(
    f"| Full model graphs against ONNX Runtime CPU | {sum(decisions)}/{len(decisions)} graph/backend runs passed |"
)
for b, rows in by_backend.items():
    headline.append(
        f"| {b.upper() if b == 'cpu' else 'WebGPU'} gradients against PyTorch | {sum(r['passed'] for r in rows):,}/{len(rows):,} graphs passed |"
    )
for name, record in (("Native", steps), ("Edge", browser)):
    if len(record.get("losses", [])) != len(train["losses"]):
        headline.append(f"| {name} TinyLM | Incomplete loss curve |")
        continue
    error = max(
        abs(x - y) for x, y in zip(record["losses"], train["losses"], strict=True)
    )
    status = "passed" if record["passed"] else "failed"
    headline.append(
        f"| {name} TinyLM, {train['parameter_count']:,} parameters | {len(train['losses'])} AdamW steps {status}, largest loss difference {error:.3g} |"
    )
headline.extend(
    [
        "",
        "| AdamW step | PyTorch CPU loss | Native WebGPU loss | Edge WebGPU loss |",
        "|---:|---:|---:|---:|",
    ]
)
for i in sorted({0, len(train["losses"]) // 2, len(train["losses"]) - 1}):
    loss = train["losses"][i]
    cells = [
        f"{v[i]:.7f}" if i < len(v) else "missing"
        for v in (steps.get("losses", []), browser.get("losses", []))
    ]
    headline.append(f"| {i + 1} | {loss:.7f} | {cells[0]} | {cells[1]} |")
headline += ["", f"Each loss is checked with absolute tolerance {train['atol']:g} and relative tolerance {train['rtol']:g}.",
             "", "![TinyLM losses and absolute differences per training step](results/tinylm-curves.png)",
             "", "<!-- measured:end -->"]
readme = ROOT / "README.md"
body = readme.read_text(encoding="utf-8")
start = "<!-- measured:start -->"
end = "<!-- measured:end -->"
if start in body:
    before, rest = body.split(start, 1)
    _, after = rest.split(end, 1)
else:
    before, after = body.split("## Evidence", 1)
    after = "\n\n## Evidence" + after
readme.write_text(before + "\n".join(headline) + after, encoding="utf-8")
