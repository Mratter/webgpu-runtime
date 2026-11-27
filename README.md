# A Rust tensor runtime for WebGPU

This runtime loads ONNX graphs, runs them on the CPU or GPU, and differentiates a fixed-shape graph for training. The native application and the browser use the same Rust interpreter, reverse pass and WGSL generator. The browser demo generates text with GPT-2, transcribes audio with Whisper and trains TinyLM from shared initial weights.

<!-- measured:start -->
## Measured on the local machine

NVIDIA GeForce RTX 3050 (Vulkan, DiscreteGpu). Suite tag v1.18.0.

| Check | Result |
|---|---|
| CPU ONNX node cases | 876/1,450 passed, 573 unsupported, 1 failed |
| WebGPU ONNX node cases | 762/1,450 passed, 687 unsupported, 1 failed |
| WebGPU passes without a compute dispatch | 49 |
| Full model graphs against ONNX Runtime CPU | 10/10 graph/backend runs passed |
| CPU gradients against PyTorch | 939/940 graphs passed |
| WebGPU gradients against PyTorch | 939/940 graphs passed |
| Native TinyLM, 10,573,440 parameters | 240 AdamW steps passed, largest loss difference 7.15e-06 |
| Edge TinyLM, 10,573,440 parameters | 240 AdamW steps passed, largest loss difference 1.57e-05 |

| AdamW step | PyTorch CPU loss | Native WebGPU loss | Edge WebGPU loss |
|---:|---:|---:|---:|
| 1 | 7.6573439 | 7.6573415 | 7.6573415 |
| 121 | 5.8531680 | 5.8531718 | 5.8531713 |
| 240 | 5.3432064 | 5.3432059 | 5.3432059 |

Each loss is checked with absolute tolerance 0.0005 and relative tolerance 0.0001.

![TinyLM losses and absolute differences per training step](results/tinylm-curves.png)

<!-- measured:end -->

## Evidence

| Question | Reproduction | Raw results |
|---|---|---|
| How many official node cases pass? | `scripts/check.ps1` | [Counts](results/summary.md), [every case](results/conformance.json), [Rust tests](results/tests.json) |
| Do real ONNX files produce the expected outputs? | `oracle/models.py MODEL BACKEND` | [ResNet-50](results/resnet50-webgpu.json), [GPT-2](results/gpt2-webgpu.json), [Whisper tiny](results/whisper-tiny-webgpu.json), [MonoDiffuse](results/monodiffuse-webgpu.json). Matching CPU records are in the same directory. |
| Does backpropagation agree with PyTorch? | `oracle/gradients.py`, then `cargo run --release --locked --bin gradients` | [Per-graph gradients](results/gradients.json), [LayerNormalization precision check](results/layer-precision.json) |
| Does TinyLM learn at the same rate on the same batches? | `oracle/tinylm.py`, then `cargo run --release --locked --bin train` and `oracle/demo.py tinylm` | Losses from [PyTorch](results/tinylm-pytorch.json), [native WebGPU](results/tinylm-native.json) and [Edge](results/browser-tinylm.json) |
| Does the page use real models? | `oracle/demo.py gpt2` and `oracle/demo.py whisper-tiny` | [Greedy continuation](results/browser-gpt2.json), [recorded speech](results/browser-whisper-tiny.json) |
| How fast is inference on this machine? | `oracle/benchmark.py BACKEND`, then `python scripts/report.py` | [Model timings and compiler experiments](BENCHMARKS.md) |

The node suite counts every directory in the pinned release. A pass requires every output in every dataset to match shape, type and value. Unsupported cases keep their place in the denominator. A numerical mismatch makes the check command exit nonzero after writing the report. The pinned AveragePool fixture rounds its expected values more coarsely than the comparison tolerance. The diagnostic records both ONNX Runtime and the double-precision arithmetic for its first window. [Pooling discrepancy](results/pool-precision.json)

The model checks use seeded inputs and inspect all outputs, including decoder caches. The diffusion check covers a single denoising call. The TinyLM comparison covers the full recorded AdamW run with identical story tokens and dropout masks. The gradient ledger retains a float32 LayerNormalization discrepancy on both backends. Operator and dtype coverage varies by backend. GPU storage supports float32, signed int32 and promoted binary16. Supported binary16 arithmetic rounds the result at each operator boundary. Control flow, sequences, external tensor files and some ONNX operator variants remain unsupported.

## Run locally on Windows

Install rustup, Python and the MSVC build tools. From the repository root:

```powershell
./scripts/check.ps1
```

Both oracle environments, the pinned models, Edge, the browser comparator and the WASM toolchain are already present on the measurement machine. The following command reuses them. On another checkout, point `TENSOR_ORACLE_PYTHON` and `TENSOR_CUDA_PYTHON` at existing Python interpreters with the oracle packages. The measured package versions are recorded in the model, gradient and speed reports.

```powershell
$env:UV_CACHE_DIR = 'E:\Flagships\_cache\uv'
./scripts/check.ps1 -All
```

The model fetcher verifies project files, then checks the shared Hugging Face cache under `E:\Flagships\_cache\hf`. Its default network allowance is zero. For a missing asset, the error gives the number of uncached bytes. An intentional fetch takes the remaining byte allowance via `--download-budget`. Apply the metered-download rules in AGENTS.md before using that option. The shared package cache and existing environments are the first places to look for missing tools.

TinyLM fixture generation reads the owner's model and story token file from `E:\TinyLM`. To run just the page after preparing the assets:

```powershell
python scripts/fetch_models.py
& data/oracle-env/Scripts/python.exe oracle/tinylm.py
./scripts/build_web.ps1
python scripts/serve_web.py
```

Open the loopback URL printed by the server. The first action loads that model into the tab. All inference and training run locally. [Architecture tour](docs/TOUR.md) · [Dependencies](DEPENDENCIES.md) · [Session record](PROGRESS.md)
