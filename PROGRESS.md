# Runtime progress

The native CPU, native WebGPU and Edge paths are working. Verification covers the ONNX node suite, all four model families, compiler passes, reverse-mode differentiation, TinyLM training, the browser demos and the two external speed comparisons. The README contains the script-generated totals. Raw reports live in `results/`.

The latest node run passed 876 of 1,450 cases on CPU and 618 on WebGPU. The same AveragePool fixture accounts for the only failed comparison on each backend. Of the WebGPU passes, 49 completed without a dispatch. GPU boolean and size operators also run the ONNX mask expansions. The expanded weighted loss now passes after the WebGPU reduction started summing in blocks. All 23 Rust tests passed. [Node ledger](results/conformance.json) · [Rust tests](results/tests.json)

All ten native model graph/backend comparisons passed. The gradient generator covers 940 graphs. CPU and WebGPU each pass 939 at the fixed PyTorch tolerance. Native and Edge both match the owner's 10,573,440-parameter TinyLM over all three AdamW updates. The raw training record includes the weight digest and the story-token offsets. [Model checks](oracle/models.py) · [Gradient records](results/gradients.json) · [Training reference](results/tinylm-pytorch.json)

Both external timing comparisons now cover all five graph files on the RTX 3050. The fixed-input PyTorch CUDA traces and ONNX Runtime Web returned the expected tensors for every row. The benchmark report records the raw samples and all slowdowns. [Benchmarks](BENCHMARKS.md) · [Native comparator](results/speed-pytorch-cuda.json) · [Browser comparator](results/speed-ort-webgpu.json)

## Milestones

| Stage | What runs and how to reproduce it |
|---|---|
| M0 | `scripts/check.ps1` validates the archive and extracted fixtures, builds the locked Rust project, runs the tests and evaluates every node case. `-All` also runs the external oracles. |
| M1 | The CPU interpreter supports the pinned GPT-2, Whisper, ResNet-50 and MonoDiffuse exports. CPU float16 and float64 support includes arithmetic, matrix products, pooling, reductions and softmax. The shape pass follows input dimensions and small integer expressions. A value-dependent shape can still require a traced forward call. |
| M2 | Native WebGPU runs the same node suite. A seeded differential test builds branching and shared-input graphs and compares the GPU with the CPU. The case ledger counts dispatches. A metadata-only pass can have none. |
| M3 | The executor folds bounded constants, fuses a unary consumer with a single-use producer, and releases buffers at last use. `cargo run --release --locked --bin passes` measures each switch on the same graph and checks exact CPU equivalence. The allocation metric counts distinct graph buffers before expired inputs are released. |
| M4 | `oracle/models.py` compares all outputs from the pinned ResNet-50, GPT-2, Whisper tiny encoder and decoder, and conditional MNIST denoiser against ONNX Runtime CPU. Shapes, inputs, model digests, tolerances and per-output errors are in the model reports. |
| M5 | The reverse pass appends ordinary instructions to the IR. Index adjoints sum repeated positions. Normalization and classification losses can lower to differentiable primitives. `oracle/gradients.py` generates forward probes and input gradients with PyTorch. The TinyLM check imports the owner's transformer, exports seeded weights and tied embeddings, then supplies the same story tokens and dropout masks to all three runs. SGD and AdamW share gradient validation before weight updates. |
| M6 | `scripts/build_web.ps1` builds the WASM module. `oracle/browser.py` runs the pinned matrix-product case in Edge. `oracle/demo.py` drives GPT-2 generation, Whisper transcription and live TinyLM training through the page. The speech check compares the entire normalized recording transcript. |
| M7 | `oracle/benchmark.py` runs one backend at a time and checks every timed graph's output against ONNX Runtime CPU. `scripts/report.py` renders [the benchmark tables](BENCHMARKS.md) and README totals. [The tour](docs/TOUR.md) follows the source from protobufs to the page and answers review questions. |

## Evidence and limits

- The ONNX v1.18.0 archive contains the serialized node cases. The newer release archive tried during M0 lacked the fixture directory. Keep the pinned bytes and count unsupported cases. [Suite pin](scripts/onnx.json) · [Case ledger](results/conformance.json)
- The AveragePool ceil-mode case stores its expected answer rounded to four decimal places. The diagnostic computes the first padded window in float64 and runs ONNX Runtime CPU on the original protobuf. Both disagree with the stored expected value at the existing tolerance. The runner continues to report the failure. [Diagnostic](oracle/pool_precision.py) · [Raw values](results/pool-precision.json)
- The float32 LayerNormalization gradient misses the fixed tolerance on both backends for the same input. PyTorch's float64 calculation from the identical input bytes is closer to the runtime at the first differing element. Preserve the float32 comparison. [PyTorch probes](results/gradients.json) · [Precision comparison](results/layer-precision.json)
- GPU compute uses float32 storage. Shape metadata, small constant expressions and the optimizer update can run on the host. Initializers upload on each inference. The browser text demo recomputes the prompt at each decoding step. Model equivalence uses seeded inputs. The denoiser comparison covers a single timestep, and the TinyLM evidence covers a short training run.
- Strings, sequences, control flow, external tensor data, arbitrary opsets and several dtype/operator combinations remain outside the implemented subset. Gradients specialize to concrete shapes. Only the local NVIDIA adapter and Edge installation have hardware measurements.
- Browser WGSL validation rejected a compile-time bitcast producing a nonfinite value that Vulkan accepted. The generator now constructs those values from runtime bits. Fetching large model files also exposed interrupted transfers. Verified byte ranges recovered the large models during initial setup. With metering in effect, the fetcher now checks the shared cache first, preserves interrupted partial files, and applies an explicit remaining transfer budget.
- Keep the CPU PyTorch environment separate from the native CUDA timing environment. The fixed-input PyTorch trace uses the tensors and weights of each pinned ONNX export. Model loading, tracing and oracle comparisons stay outside the timed region. Run each timing backend independently.

## Downloads and the metered connection

The following large artifacts were acquired before the bandwidth section was added to AGENTS.md. Sizes are the complete package or file lengths. The GPT-2 and CUDA transfers required retries, so these lengths are lower bounds on the traffic. The setup did not log total wire bytes.

| Artifact | Bytes | Use |
|---|---:|---|
| GPT-2 model.onnx | 498,126,358 | GPT-2 output, browser generation and speed checks |
| ResNet-50 ONNX | 102,576,593 | Image-model correctness and speed |
| Whisper tiny encoder ONNX | 32,909,539 | Audio features and encoder timing |
| Whisper tiny decoder ONNX | 118,406,656 | Decoder outputs, transcription and timing |
| onnxruntime-web 1.24.3 npm archive | 30,848,838 | Same-browser WebGPU comparator |
| Rust 1.100.0 wasm32-unknown-unknown standard library archive | 23,018,664 | Compile the runtime for Edge with the pinned Rust toolchain |
| torch 2.9.1+cu128 Windows wheel | 2,862,036,321 | Native PyTorch CUDA comparator on the RTX 3050 |

The Rust standard library size comes from the official distribution server's HTTP headers. The official CUDA wheel and both Python environments remain in the project. The final full verification used installed tools and cached data. All inputs needed for these checks are available locally. The current limits are 100 MB per download and 300 MB total across the project's new downloads without owner approval.

## Next work

1. Profile re-uploaded weights and the largest kernels on the measured model graphs. Keep the complete output comparisons alongside each timing.
2. Extend GPU integer storage and mixed-precision arithmetic. Recheck adapter limits and measure on another WebGPU implementation when one is available.
3. Return to the unsupported operator inventory using the failed and unsupported case names in the node ledger. Keep the original denominators and tolerances.
