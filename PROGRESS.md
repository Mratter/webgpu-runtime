# Runtime progress

M7 is complete; this round extended ONNX node-suite coverage. The pinned v1.18.0 suite passes 1,346/1,450 cases on the CPU backend and 1,087/1,450 on WebGPU, up from 889 and 809 ([conformance.json](results/conformance.json), from `scripts/check.ps1`). The model, gradient and TinyLM checks were rerun and pass: 10/10 model graph runs, 949/950 gradient graphs per backend, 240 TinyLM steps. [Headline table](README.md#measured-on-the-local-machine) · [Architecture](docs/TOUR.md)

## Coverage added this round

- Every ONNX tensor type on the CPU: unsigned and narrow integers, strings, bfloat16, float8, float4 and 4-bit integers ([small.rs](src/small.rs)).
- The same types on WebGPU. Narrow integers widen into words; int64, uint64 and double keep exact bits in two word planes, with exact WGSL integer arithmetic and IEEE double addition, comparison, fmod and conversions ([layout.rs](src/gpu/layout.rs), [wide.rs](src/gpu/wide.rs)). Double multiplication, division and transcendental functions are unsupported on the GPU.
- CPU-only operator families behind `Op::Extended` ([extended.rs](src/extended.rs)): quantization, Resize, Attention, RNN/GRU/LSTM, control flow with sequences and optionals, string operators and LabelEncoder, ConvTranspose, GridSample, Pad, TopK, the Scatter family and others. Attention, Resize, Quantize/DequantizeLinear, Dropout and Pad also run on WebGPU.
- GPU float division applies one fused residual correction.

## Known failures (documented, tolerances unchanged)

- AveragePool ceil fixture, both backends: [averagepool.md](results/averagepool.md).
- Four int8 QLinearMatMul fixtures wrap where the specification saturates (CPU): [qlinearmatmul.md](results/qlinearmatmul.md).
- Bicubic GridSample fixture stores four-decimal values (CPU): [gridsample-bicubic.md](results/gridsample-bicubic.md).

## Next

1. Remaining CPU gaps by count: ImageDecoder (needs image codecs), NonMaxSuppression, TfIdfVectorizer, RotaryEmbedding, Unique, DFT/STFT, Einsum, Col2Im, DeformConv, RoiAlign; random operators (Bernoulli, random Dropout masks) stay unsupported.
2. WebGPU ports of the CPU-only families, largest first: strings stay CPU-only; GridSample, ConvTranspose, the recurrent layers and TopK are the next candidates.
3. Rerun the Edge browser checks (`oracle/browser.py`, `oracle/demo.py`), which this round did not repeat.

Dead ends: signed `%` on negative i32 operands gave wrong reads on this driver, so kernels compute remainders on unsigned values. `quantizeToF16` is undefined outside the finite half range, so `to_f16` handles overflow explicitly.

## Bandwidth

This round downloaded nothing. All verification used local model and fixture files. The large transfers below predate metering. Their file lengths are lower bounds on historical traffic because some downloads were retried.

| Artifact | Bytes | Use |
|---|---:|---|
| GPT-2 model.onnx | 498,126,358 | GPT-2 output, browser generation and speed checks |
| ResNet-50 ONNX | 102,576,593 | Image-model correctness and speed |
| Whisper tiny encoder ONNX | 32,909,539 | Audio features and encoder timing |
| Whisper tiny decoder ONNX | 118,406,656 | Decoder outputs, transcription and timing |
| onnxruntime-web 1.24.3 npm archive | 30,848,838 | Same-browser WebGPU comparator |
| Rust 1.100.0 wasm32-unknown-unknown standard library archive | 23,018,664 | Compile the runtime for Edge with the pinned Rust toolchain |
| torch 2.9.1+cu128 Windows wheel | 2,862,036,321 | Native PyTorch CUDA comparator on the RTX 3050 |
