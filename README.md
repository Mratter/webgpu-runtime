This Rust tensor runtime executes ONNX graphs on a CPU. The interpreter supports float32 arithmetic, matrix products, grouped convolution, normalization and classification losses. It can also run some attention graphs when the ONNX file expresses attention as primitive operators. Direct Attention nodes and the WebGPU backend are still open.

Run `./scripts/check.ps1` in PowerShell with Python and rustup installed. The first run downloads the pinned toolchain, crates and official node tests. Each subsequent run checks the fixture bytes against the pinned archive before building. A case passes when every output in every dataset matches in shape, data type and value. The report records the floating-point tolerances and the first reason each unfinished case stopped.

[Measured results](results/summary.md) · [Per-case outcomes](results/conformance.json) · [Current work](PROGRESS.md)
