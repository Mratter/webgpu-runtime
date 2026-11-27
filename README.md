# A Rust tensor runtime for WebGPU

This runtime loads ONNX graphs, runs them on the CPU or GPU, and differentiates a fixed-shape graph for training. The native application and the browser use the same Rust interpreter, reverse pass and WGSL generator. The browser demo generates text with GPT-2, transcribes audio with Whisper and trains TinyLM from shared initial weights.

<!-- measured:start -->
## Measured on the local machine

NVIDIA GeForce RTX 3050 (Vulkan, DiscreteGpu). Suite tag v1.18.0.

| Check | Result |
|---|---|
| CPU ONNX node cases | 876/1,450 passed, 573 unsupported, 1 failed |
| WebGPU ONNX node cases | 618/1,450 passed, 831 unsupported, 1 failed |
| WebGPU passes without a compute dispatch | 49 |
| Full model graphs against ONNX Runtime CPU | 10/10 graph/backend runs passed |
| CPU gradients against PyTorch | 939/940 graphs passed |
| WebGPU gradients against PyTorch | 939/940 graphs passed |
| Native TinyLM, 10,573,440 parameters | 3 AdamW steps passed, largest loss difference 2.38e-06 |
| Edge TinyLM, 10,573,440 parameters | 3 AdamW steps passed, largest loss difference 2.38e-06 |

| AdamW step | PyTorch CPU loss | Native WebGPU loss | Edge WebGPU loss |
|---:|---:|---:|---:|
| 1 | 7.6573439 | 7.6573415 | 7.6573415 |
| 2 | 7.4986234 | 7.4986258 | 7.4986258 |
| 3 | 7.5759907 | 7.5759912 | 7.5759912 |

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

The model checks use seeded inputs and inspect all outputs, including decoder caches. The diffusion check covers a single denoising call. The TinyLM comparison covers a short AdamW run with identical story tokens and dropout masks. The gradient ledger retains a float32 LayerNormalization discrepancy on both backends. Operator and dtype coverage varies by backend. GPU arithmetic uses float32. Control flow, sequences, external tensor files and some ONNX operator variants remain unsupported.

## Run locally on Windows

Install rustup, Python and the MSVC build tools. From the repository root:

```powershell
./scripts/check.ps1
```

The extended checks use two Python environments to keep the PyTorch CPU reference separate from the CUDA timing installation. The commands below use the package versions recorded on the measurement machine. Use a CUDA-compatible NVIDIA driver, Edge and Python 3.13 for this setup.

```powershell
python -m venv data/oracle-env
$oracle = 'data/oracle-env/Scripts/python.exe'
& $oracle -m pip install numpy==2.2.5 onnx==1.20.1 onnxruntime==1.24.2 playwright==1.65.2
& $oracle -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m venv data/cuda-env
$cuda = 'data/cuda-env/Scripts/python.exe'
& $cuda -m pip install numpy==2.2.5 onnx==1.20.1 onnxruntime==1.24.2
& $cuda -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
npm install --prefix data/browser-oracle --cache data/npm-cache --ignore-scripts onnxruntime-web@1.24.3
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked -j 6
./scripts/check.ps1 -All
```

The full check fetches model and tokenizer files by digest. TinyLM fixture generation reads the owner's model and story token file from `E:\TinyLM`. To run just the page after preparing the assets:

```powershell
python scripts/fetch_models.py
& data/oracle-env/Scripts/python.exe oracle/tinylm.py
./scripts/build_web.ps1
python scripts/serve_web.py
```

Open the loopback URL printed by the server. The first action loads that model into the tab. All inference and training run locally. [Architecture tour](docs/TOUR.md) · [Dependencies](DEPENDENCIES.md) · [Session record](PROGRESS.md)
