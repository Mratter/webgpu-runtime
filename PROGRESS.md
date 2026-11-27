# Runtime progress

M7 is complete. Final verification ran through `scripts/check.ps1 -All`. The [headline table](README.md#measured-on-the-local-machine) and [benchmarks](BENCHMARKS.md) are generated from the raw results. Run `python scripts/serve_web.py` to open the demo locally. [Architecture and code-review questions](docs/TOUR.md)

The GPU trainer keeps weights, gradients and both AdamW moments on the device. Native and Edge read the loss and gradient validity flags at each update. Warm inference batches host readback, retains constant transposes and fuses single-use expressions. The [native profiles](results/native-profile-final.json) count dispatches, logical buffer writes, allocations and staged reads.

Two comparisons retain their original failures. The [AveragePool note](results/averagepool.md) gives the upstream fixture values. The [LayerNormalization note](results/layer-normalization.md) compares the generated backward probe at two precisions. The node suite passes 889/1,450 on CPU and 809/1,450 on WebGPU. Both backends pass 949/950 gradient graphs. The full check returns nonzero for the two documented discrepancies.

**Optional follow-up:** decide whether the AveragePool fixture merits an upstream report, run the same checks on a second adapter, and extend the TinyLM trajectory before drawing longer-run conclusions.

## Bandwidth

All verification used local model and fixture files. No new package, model or dataset downloads. The large transfers below predate metering. Their file lengths are lower bounds on historical traffic because some downloads were retried.

| Artifact | Bytes | Use |
|---|---:|---|
| GPT-2 model.onnx | 498,126,358 | GPT-2 output, browser generation and speed checks |
| ResNet-50 ONNX | 102,576,593 | Image-model correctness and speed |
| Whisper tiny encoder ONNX | 32,909,539 | Audio features and encoder timing |
| Whisper tiny decoder ONNX | 118,406,656 | Decoder outputs, transcription and timing |
| onnxruntime-web 1.24.3 npm archive | 30,848,838 | Same-browser WebGPU comparator |
| Rust 1.100.0 wasm32-unknown-unknown standard library archive | 23,018,664 | Compile the runtime for Edge with the pinned Rust toolchain |
| torch 2.9.1+cu128 Windows wheel | 2,862,036,321 | Native PyTorch CUDA comparator on the RTX 3050 |
