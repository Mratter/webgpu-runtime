"""Render the benchmark tables using only the checked-in measurements."""

import json
import statistics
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
speed_ranges = []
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
    ratios = []
    for key, pin in pins.items():
        pair = [table.get(key, {}) for table in records]
        for r in pair:
            if r and r["sha256"] != pin["sha256"]:
                raise ValueError(f"stale model hash for {key}")
        ms = [r["median_ms"] if r.get("passed") else None for r in pair]
        fields = [f"{v:.2f}" if v is not None else "unverified" for v in ms]
        ratio = f"{ms[0] / ms[1]:.2f}×" if all(v is not None for v in ms) else "—"
        if all(v is not None for v in ms):
            ratios.append(ms[0]/ms[1])
        lines.append(f"| {key} | {fields[0]} | {fields[1]} | {ratio} |")
    sources = [
        f"[{b} samples](results/speed-{b}.json)"
        for b in (local, other)
        if (RESULTS / f"speed-{b}.json").exists()
    ]
    lines += ["", " · ".join(sources), ""]
    if len(ratios) == len(pins):
        speed_ranges.append(
            f"| {title} inference vs {judge} | {min(ratios):.2f}–{max(ratios):.2f}× the comparator's time across {len(ratios)} graph files |"
        )

repeat_file = RESULTS / "repeat-gpt2.json"
if repeat_file.exists():
    repeat = json.loads(repeat_file.read_text())
    if repeat["sha256"] != pins[repeat["model"]]["sha256"]:
        raise ValueError("GPT-2 repeat used a different model")
    lines += [
        "## Native GPT-2 repeatability",
        "",
        "Two additional trials alternate which engine runs first. Each measurement starts a fresh process and uses the same inputs, warmups, repeats and output checks as the main table.",
        "",
        "| First engine | Runtime ms | PyTorch CUDA ms | Runtime / CUDA |",
        "|---|---:|---:|---:|",
    ]
    ratios = []
    for pair in (repeat["trials"][:2], repeat["trials"][2:]):
        times = {r["backend"]: r["median_ms"] for r in pair if r["passed"]}
        if len(times) != 2:
            lines.append("| " + pair[0]["backend"] + " | unverified | unverified | — |")
            continue
        local, other = (times[k] for k in ("runtime-native", "pytorch-cuda"))
        ratios.append(local / other)
        lines.append(
            f"| {pair[0]['backend']} | {local:.2f} | {other:.2f} | {local / other:.2f}× |"
        )
    if len(ratios) == 2:
        speed_ranges.append(
            f"| Native GPT-2, two fresh-process repeats | {min(ratios):.2f}–{max(ratios):.2f}× PyTorch CUDA time |"
        )
    lines += [
        "",
        "[Raw repeat samples](results/repeat-gpt2.json) · [Repeat harness](oracle/repeat_native.py)",
        "",
    ]

profile_files = [
    "native-profile-before",
    "native-profile-after",
    "native-profile-tiled",
    "native-profile-final",
]
if all((RESULTS / f"{f}.json").exists() for f in profile_files):
    stages = [
        {r["model"]: r for r in json.loads((RESULTS / f"{f}.json").read_text())}
        for f in profile_files
    ]
    lines += [
        "## Native dispatch, transfers and kernels",
        "",
        "Wall-clock medians below use the normal inference path. A separate warmed replay fences each instruction and records host time including submission and waiting. Those serialized times identify expensive operators but do not add up to the normal latency. Scratch allocation counts new buffers requested by the runtime. Output bytes count logical writes, independent of GPU cache behavior.",
        "",
        "| Graph | Before ms | Batched reads, resident transposes, split Gemm, blocked conv ms | Tiled kernels and shape cache ms | Final ms | Dispatches before → final | Read maps before → final | Scratch allocated per call, MiB before → final |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, pin in pins.items():
        rows = [s[key] for s in stages]
        if any(r["sha256"] != pin["sha256"] for r in rows):
            raise ValueError(f"profile pin mismatch for {key}")
        times = [
            f"{statistics.median(r['milliseconds']):.2f}" if r["passed"] else "failed"
            for r in rows
        ]
        a, b = rows[0], rows[-1]
        maps = [r["serialized"]["staging_maps"] for r in (a, b)]
        alloc = [r["serialized"]["allocated_scratch_bytes"] / 2**20 for r in (a, b)]
        lines.append(
            "| "
            + " | ".join(
                [
                    key,
                    *times,
                    f"{a['dispatches']} → {b['dispatches']}",
                    f"{maps[0]} → {maps[1]}",
                    f"{alloc[0]:.1f} → {alloc[1]:.1f}",
                ]
            )
            + " |"
        )
    encoder_key = next(k for k in pins if k.endswith("/encoder_model.onnx"))
    encoder = stages[-1][encoder_key]["serialized"]
    lines += [
        "",
        " · ".join(f"[{f}](results/{f}.json)" for f in profile_files),
        "",
        "GPT-2 used to transpose the immutable embedding matrix on every call and map each decoder output separately. The session now retains the transposed matrix. All outputs that fit in one staging buffer share a map. Short-prompt Gemm divides the contraction into partial sums. ResNet convolutions reuse each input across output filters. Large convolutions and matrix products share tiles through workgroup memory. The final kernels use separate WGSL vector accumulators for each tile, apply inference BatchNormalization as convolution writes its output, fuse consecutive single-use elementwise expressions and reduce long softmax rows across lanes.",
        "",
        "[Convolution and BatchNormalization trial](results/conv-batchnorm.json) · [Unrolled tile trial](results/native-profile-unrolled.json) · [Reproduce the final profile](oracle/native_profile.py)",
        "",
        f"The Whisper encoder returns {encoder['staging_bytes'] / 2**20:.1f} MiB per timed call, including the exported caches. Batching cuts map and queue overhead. The benchmark still copies every byte because it compares every named output.",
        "",
        "PyTorch calls CUDA matrix and convolution libraries. This implementation issues shape-specific WGSL dispatches and creates bind groups as it walks the ONNX graph. GPT-2 still runs hundreds of small operations, while ResNet spends most of its serialized operator time inside convolution. These measurements establish the gap on this adapter. They do not establish a lower bound for WebGPU.",
        "",
    ]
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
throughputs = []
for label, file in [
    ("Native WebGPU", "tinylm-native.json"),
    ("Edge WebGPU", "browser-tinylm.json"),
    ("PyTorch CUDA", "tinylm-cuda.json"),
]:
    r = read(file) if (RESULTS / file).exists() else {}
    complete = r.get("passed") and len(r.get("seconds", [])) == train["steps"]
    throughputs.append((label, file, r.get("tokens_per_second") if complete else None))
lines += [
    "",
    "## TinyLM training throughput",
    "",
    "Elapsed step time includes batch upload, forward, backward, AdamW and synchronization. The runtime also reads the loss and gradient validity flags. File I/O, batch preparation and chart drawing sit outside the timer. Edge includes decoding the prepared protobufs in WASM. PyTorch uses token IDs and the owner's embedding layer. The ONNX training graph takes one-hot tokens and targets. Each rate includes the first step.",
    "",
    "| Engine | Tokens/s across the full loss curve |",
    "|---|---:|",
]
for label, file, rate in throughputs:
    measured = f"{rate:,.1f}" if rate is not None else "unverified"
    source = f"[{label}](results/{file})" if (RESULTS / file).exists() else label
    lines.append(f"| {source} | {measured} |")
lines += [
    "",
    "[PyTorch timing harness](oracle/training_speed.py) · [Native](src/bin/train.rs) · [Edge](web/demo.js)",
]
(ROOT / "BENCHMARKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
headline.extend(speed_ranges)
if throughputs:
    headline.append(
        "| TinyLM training throughput | "
        + " · ".join(
            f"{label} {rate:,.0f} tokens/s"
            if rate is not None
            else f"{label} unverified"
            for label, _, rate in throughputs
        )
        + " |"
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
