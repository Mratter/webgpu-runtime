# M1 in progress

M0 is complete. The CPU interpreter passes 788 of 1,450 official ONNX node cases. The other 662 stopped on unsupported features. There were no failed comparisons or execution errors. WebGPU has no implementation and receives zero passes. Run `./scripts/check.ps1` to reproduce the [summary](results/summary.md) and [case records](results/conformance.json).

## Resume here

1. Extend tensor storage, decoding, casting and comparison to float64 and float16. Start with the unsupported tensor-type reasons in the JSON. Test float16 ties, subnormals, infinities and NaNs before extending arithmetic.
2. Add pooling to the CPU backend. MaxPool needs optional indices as well as values. AveragePool needs explicit coverage for padding and the divisor at a window boundary.
3. Implement the direct Attention node. The suite contains both native nodes and expanded graphs. Compare their results for masks, grouped heads and key/value cache outputs.

## What runs

`src/onnx.rs` decodes the protobuf fields the loader uses. `Program::load` in `src/ir.rs` resolves inputs, initializers, attributes and named outputs, then checks graph edges. `Program::run` in `src/cpu.rs` validates input dimensions and interprets those instructions. Kernels infer concrete output shapes from their operands. Static whole-graph shape propagation is still open.

The arithmetic path covers elementwise broadcasting, matrix products, grouped convolution, reductions, normalization and classification losses. The shape path includes signed slices, gathers, split outputs and triangular masks. Expanded causal attention and rotary embedding fixtures run through these primitives. Passing an expanded graph does not establish support for the corresponding direct node.

`src/bin/conformance.rs` reads every case directory, checks every expected output and writes both result files. Integers and booleans compare exactly. Float32 uses an absolute tolerance of 1e-6 and a relative tolerance of 1e-5 against the expected value. NaNs must match NaNs, and infinities must match in sign. A regression test deliberately changes the last output in a second synthetic dataset and checks that the case fails.

## Decisions and limits

- The v1.23.2 ONNX release archive did not contain the serialized node-test directory. The v1.18.0 archive does. `scripts/onnx.json` pins its tag and SHA-256. A fetch into an empty cache reproduced the fixtures.
- ONNX describes Range arguments as scalars. The pinned RMSNormalization expansions encode the starting axis and step as one-element vectors. Range accepts both forms. Trilu accepts the same forms for the diagonal in expanded causal attention. Other shapes are rejected. [Range specification](https://onnx.ai/onnx/operators/onnx__Range.html)
- Some reductions and dot products accumulate in float64 and return float32. The CPU reference favors readable arithmetic. It keeps intermediate tensors until the graph finishes.
- Storage currently covers float32, int32, int64 and bool. Operator coverage varies by type and opset. Control flow, external tensor data, sparse and sequence values still need work. Real-model agreement, training, browser execution and speed remain unmeasured.
