# CPU and WebGPU work

The CPU runner now executes local and global pooling. Float16 and float64 work through decoding, casts, shape operations and basic arithmetic. The current CPU result is 854/1,450 with one failed comparison. The v1.18.0 AveragePool ceil-mode fixture hard-codes four decimal places. Its first window averages to 0.15105554 and the expected value is 0.1511. The runner retains the original tolerance and returns a failing exit code. See the [case records](results/conformance.json).

The native WebGPU runner executes the same suite on the RTX 3050. It passes 168 cases and fails the same rounded pooling fixture. The generated graph test compares multi-node GPU results with the CPU interpreter. The GPU keeps float32 activations in storage buffers between nodes and reads back graph outputs.

ResNet-50 passes against ONNX Runtime CPU on both backends for the seeded input in `oracle/models.py`. Run `python scripts/fetch_models.py resnet50`, build `cargo build --locked --release --bin infer`, then run the oracle once per backend. The oracle needs NumPy, ONNX and ONNX Runtime. [CPU](results/resnet50-cpu.json) · [GPU](results/resnet50-webgpu.json).

The WASM build runs an official MatMul fixture in Edge. Install the wasm32-unknown-unknown Rust target and wasm-bindgen-cli matching Cargo.lock, then run `scripts/build_web.ps1` and `python oracle/browser.py` with Python Playwright and Edge installed. The browser reported BrowserWebGpu without a hardware name. [Browser comparison](results/browser.json).

Next are the Whisper and GPT-2 graphs, graph lifetime planning and training. The browser currently exposes a matrix product.


## What runs

`src/onnx.rs` decodes the protobuf fields the loader uses. `Program::load` in `src/ir.rs` resolves inputs, initializers, attributes and named outputs, then checks graph edges. `Program::run` in `src/cpu.rs` validates input dimensions and interprets those instructions. Kernels infer concrete output shapes from their operands. Static whole-graph shape propagation is still open.

The arithmetic path covers elementwise broadcasting, matrix products, grouped convolution, reductions, normalization and classification losses. The shape path includes signed slices, gathers, split outputs and triangular masks. Expanded causal attention and rotary embedding fixtures run through these primitives. Passing an expanded graph does not establish support for the corresponding direct node.

`src/bin/conformance.rs` reads every case directory, checks every expected output and writes both result files. Integers and booleans compare exactly. Float32 uses an absolute tolerance of 1e-6 and a relative tolerance of 1e-5 against the expected value. NaNs must match NaNs, and infinities must match in sign. A regression test deliberately changes the last output in a second synthetic dataset and checks that the case fails.

## Decisions and limits

- The v1.23.2 ONNX release archive did not contain the serialized node-test directory. The v1.18.0 archive does. `scripts/onnx.json` pins its tag and SHA-256. A fetch into an empty cache reproduced the fixtures.
- ONNX describes Range arguments as scalars. The pinned RMSNormalization expansions encode the starting axis and step as one-element vectors. Range accepts both forms. Trilu accepts the same forms for the diagonal in expanded causal attention. Other shapes are rejected. [Range specification](https://onnx.ai/onnx/operators/onnx__Range.html)
- Some reductions and dot products accumulate in float64 and return float32. The CPU reference favors readable arithmetic. It keeps intermediate tensors until the graph finishes.
- Storage covers float16, float32, float64, int32, int64 and bool. Operator coverage varies by type and opset. Control flow, external tensor data, sparse and sequence values still need work. Training and cross-runtime speed comparisons remain unmeasured.
