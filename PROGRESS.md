M0 establishes the conformance denominator from the full node directory in the ONNX v1.18.0 release. The v1.23.2 source archive omitted that directory. scripts/onnx.json pins the older archive by tag and SHA-256.

Run `./scripts/check.ps1` to rebuild the Rust executables and refresh results/. WebGPU is unimplemented. The first CPU work will decode tensors, lower nodes to the runtime IR, and compare every output of every dataset.
