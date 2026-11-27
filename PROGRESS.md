# Runtime progress

M0–M7 have working implementations. The inference session retains weights and compiles each distinct shader once per device. Scratch buffers return to a bounded pool after their last reader. GPT-2 reuses its attention cache and Whisper keeps the encoder output on the GPU. See the [speed experiments](BENCHMARKS.md) for each optimization and both external comparisons. The three-sample CUDA run still included long first calls. The latest comparison uses three warmups and nine samples on every backend. Native GPT-2 has the largest remaining gap to PyTorch CUDA.

The [node suite](results/summary.md) passes 876/1,450 on CPU and 762/1,450 on WebGPU. GPU additions include expanded attention, classification losses, int32 data and binary16 arithmetic with float32 intermediates. The [training curves](results/tinylm-curves.png) cover 240 AdamW steps on the same full-context story batches. To reproduce, use the existing environments and run `scripts/check.ps1 -All`. The page is served by `python scripts/serve_web.py`.

**Known discrepancies.** The rounded AveragePool fixture and the float32 LayerNormalization gradient miss their original tolerances. Keep both visible. [Pool diagnostic](results/pool-precision.json) · [Gradient diagnostic](results/layer-precision.json)

**Next three steps.** Profile native GPT-2 dispatch and readback costs, then the ResNet convolution kernels. Move validated AdamW updates and moments onto the GPU. Extend the remaining integer and reduction kernels using the unsupported-case ledger.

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
