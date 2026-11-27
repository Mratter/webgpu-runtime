# CPU and WebGPU work

The CPU runner now executes local and global pooling. Float16 and float64 work through decoding, casts, shape operations and basic arithmetic. The current CPU result is 859/1,450 with one failed comparison. The v1.18.0 AveragePool ceil-mode fixture hard-codes four decimal places. Its first window averages to 0.15105554 and the expected value is 0.1511. The runner retains the original tolerance and returns a failing exit code. See the [case records](results/conformance.json).

The native WebGPU runner executes the same suite on the RTX 3050. It passes 432 cases and fails the same rounded pooling fixture. The generated graph test compares multi-node GPU results with the CPU interpreter. The GPU keeps float32 activations in storage buffers between nodes and reads back graph outputs.

ResNet-50 passes against ONNX Runtime CPU on both backends for the seeded input in `oracle/models.py`. Run `python scripts/fetch_models.py resnet50`, build `cargo build --locked --release --bin infer`, then run the oracle once per backend. The oracle needs NumPy, ONNX and ONNX Runtime. [CPU](results/resnet50-cpu.json) · [GPU](results/resnet50-webgpu.json).

The WASM build runs an official MatMul fixture in Edge. Install the wasm32-unknown-unknown Rust target and wasm-bindgen-cli matching Cargo.lock, then run `scripts/build_web.ps1` and `python oracle/browser.py` with Python Playwright and Edge installed. The browser reported BrowserWebGpu without a hardware name. [Browser comparison](results/browser.json).

Whisper tiny's encoder and decoder pass on both native backends with deterministic inputs. The decoder check covers every returned key, value, logit and attention tensor. MonoDiffuse's conditional MNIST denoiser passes at a fixed timestep on both backends. These are forward-pass measurements. The JSON files in results/ include input shapes, weight hashes, backend and error for each output.

The WebGPU backend folds constant expressions and shape arithmetic, fuses a single-use producer with its next unary operation, and releases intermediate buffers after their last use. Run `cargo run --release --locked --bin passes` to compare each pass against the baseline and CPU output. Constants cost time on the measured graph. [Samples](results/compiler.json).

GPT-2 also passes the three-token forward comparison on both native backends, including the returned caches. See [CPU](results/gpt2-cpu.json) and [WebGPU](results/gpt2-webgpu.json). All four requested architectures now have native oracle measurements.

The reverse pass in `src/autodiff.rs` appends instructions to the forward program. The gradient oracle generates 290 graphs with PyTorch. Both backends pass 289 each. The same LayerNormalization input gradient misses the tolerance on both. [Raw comparisons](results/gradients.json). Run `python oracle/gradients.py` and `cargo run --release --locked --bin gradients`.

Run `python oracle/tinylm.py` with the owner's TinyLM checkout available, then `cargo run --release --locked --bin train`. The generator uses the owner's weights, story token stream, rotary frequencies and architecture with batch size one. It supplies identical dropout masks and token batches to both implementations. The native GPU and Edge matched the three-step PyTorch AdamW curve. [PyTorch](results/tinylm-pytorch.json) · [Native](results/tinylm-native.json) · [Edge](results/browser-tinylm.json).

The static page also transcribed the official Whisper JFK recording in Edge. Run `python scripts/serve_web.py` to serve model and training assets by name, or `python oracle/demo.py whisper-tiny` for the browser check. [Transcript](results/browser-whisper-tiny.json).

Next are the browser GPT-2 generation check, the external speed comparisons and the architecture tour.


## What runs

`src/onnx.rs` decodes the protobuf fields the loader uses. `Program::load` in `src/ir.rs` resolves inputs, initializers, attributes and named outputs, then checks graph edges. `Program::run` in `src/cpu.rs` validates input dimensions and interprets those instructions. Kernels infer concrete output shapes from their operands. Static whole-graph shape propagation is still open.

The arithmetic path covers elementwise broadcasting, matrix products, grouped convolution, reductions, normalization and classification losses. The shape path includes signed slices, gathers, split outputs and triangular masks. Expanded causal attention and rotary embedding fixtures run through these primitives. Passing an expanded graph does not establish support for the corresponding direct node.

`src/bin/conformance.rs` reads every case directory, checks every expected output and writes both result files. Integers and booleans compare exactly. Float32 uses an absolute tolerance of 1e-6 and a relative tolerance of 1e-5 against the expected value. NaNs must match NaNs, and infinities must match in sign. A regression test deliberately changes the last output in a second synthetic dataset and checks that the case fails.

## Decisions and limits

- The v1.23.2 ONNX release archive did not contain the serialized node-test directory. The v1.18.0 archive does. `scripts/onnx.json` pins its tag and SHA-256. A fetch into an empty cache reproduced the fixtures.
- ONNX describes Range arguments as scalars. The pinned RMSNormalization expansions encode the starting axis and step as one-element vectors. Range accepts both forms. Trilu accepts the same forms for the diagonal in expanded causal attention. Other shapes are rejected. [Range specification](https://onnx.ai/onnx/operators/onnx__Range.html)
- Some reductions and dot products accumulate in float64 and return float32. The CPU reference favors readable arithmetic. It keeps intermediate tensors until the graph finishes.
- Storage covers float16, float32, float64, int32, int64 and bool. Operator coverage varies by type and opset. Control flow, external tensor data, sparse and sequence values still need work. Cross-runtime speed comparisons are in progress.
