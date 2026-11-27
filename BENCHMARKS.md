# Inference and compiler timings

Times are median wall-clock milliseconds on the local GPU. A factor above one means this runtime took longer. The raw files contain every timed sample and the checks against ONNX Runtime CPU.

## Edge

| Model file | Runtime ms | ONNX Runtime Web ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 28.50 | 9.90 | 2.88× |
| gpt2/model.onnx | 98.70 | 63.00 | 1.57× |
| whisper-tiny/encoder_model.onnx | 278.60 | 143.70 | 1.94× |
| whisper-tiny/decoder_model.onnx | 110.00 | 73.10 | 1.50× |
| monodiffuse/mnist_conditional_fp32.onnx | 6.80 | 5.80 | 1.17× |

[runtime samples](results/speed-runtime.json) · [ort-webgpu samples](results/speed-ort-webgpu.json)

## Native

| Model file | Runtime ms | PyTorch CUDA ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 49.26 | 4.96 | 9.92× |
| gpt2/model.onnx | 79.08 | 5.24 | 15.10× |
| whisper-tiny/encoder_model.onnx | 156.75 | 34.60 | 4.53× |
| whisper-tiny/decoder_model.onnx | 57.43 | 8.51 | 6.75× |
| monodiffuse/mnist_conditional_fp32.onnx | 4.90 | 1.79 | 2.73× |

[runtime-native samples](results/speed-runtime-native.json) · [pytorch-cuda samples](results/speed-pytorch-cuda.json)

## Optimization measurements

Each column adds one change to the preceding build. Each stage used one warmup and three timed calls with host inputs and outputs. Cells are median milliseconds. Timings on this shared machine can vary between runs.

Reproduce the columns with `oracle/benchmark.py runtime-native` and `oracle/benchmark.py runtime` after building the corresponding Rust and WASM revisions (`83d8854`, `ba453b9`, `dc24bef` and `666ac6e` in table order).

### Native

| Graph | Original | Resident weights | Buffer reuse + command batching | 4 × 4 matrix kernel |
|---|---:|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 74.86 | 55.02 | 53.27 | 51.37 |
| gpt2/model.onnx | 189.50 | 86.32 | 114.34 | 84.86 |
| whisper-tiny/encoder_model.onnx | 366.69 | 367.79 | 336.00 | 157.40 |
| whisper-tiny/decoder_model.onnx | 98.98 | 77.13 | 72.60 | 60.90 |
| monodiffuse/mnist_conditional_fp32.onnx | 6.11 | 5.31 | 6.42 | 6.31 |

[Original](results/baseline-native.json) · [Resident weights](results/weights-native.json) · [Buffer reuse + command batching](results/planned-native.json) · [4 × 4 matrix kernel](results/blocked-matmul-native.json)

### Edge

| Graph | Original | Resident weights | Buffer reuse + command batching | 4 × 4 matrix kernel |
|---|---:|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 133.10 | 33.20 | 29.70 | 28.90 |
| gpt2/model.onnx | 738.50 | 111.30 | 85.40 | 95.60 |
| whisper-tiny/encoder_model.onnx | 374.30 | 408.10 | 340.30 | 272.40 |
| whisper-tiny/decoder_model.onnx | 196.20 | 119.80 | 123.00 | 98.30 |
| monodiffuse/mnist_conditional_fp32.onnx | 18.70 | 14.60 | 8.10 | 8.50 |

[Original](results/baseline-edge.json) · [Resident weights](results/weights-edge.json) · [Buffer reuse + command batching](results/planned-edge.json) · [4 × 4 matrix kernel](results/blocked-matmul-edge.json)

## Compiler passes on the model graphs

Native medians with resident weights. Each variant starts a fresh session. The separate memory probe counts distinct live graph buffers at each instruction. It excludes free pooled buffers and driver memory.

| Graph | All ms | Fusion off ms | Hold buffers ms | Dispatches, all / fusion off | Peak MiB, all / hold |
|---|---:|---:|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 49.47 | 49.94 | 49.41 | 125 / 174 | 106.6 / 200.9 |
| gpt2/model.onnx | 78.42 | 79.19 | 79.22 | 573 / 609 | 619.0 / 629.1 |
| whisper-tiny/encoder_model.onnx | 156.90 | 156.90 | 191.11 | 198 / 207 | 267.0 / 991.5 |
| whisper-tiny/decoder_model.onnx | 59.58 | 62.72 | 60.12 | 297 / 310 | 170.0 / 246.3 |
| monodiffuse/mnist_conditional_fp32.onnx | 4.73 | 4.78 | 4.71 | 114 / 114 | 0.9 / 3.9 |

[Samples and output errors](results/model-passes.json) · [Pass experiment](oracle/pass_effects.py)

## Compiler passes

wgpu identified NVIDIA GeForce RTX 3050 (Vulkan, DiscreteGpu). The graph has 25 nodes and an input shape of [512, 512]. Each trial rotates which variant runs first. Each output is compared elementwise with the CPU reference. Peak graph storage counts distinct live buffers, including the new output before the inputs are released. Driver scratch space, shader temporaries and staging buffers fall outside this count.

| Enabled passes | Median ms | Peak graph buffers, MiB | Exact CPU match |
|---|---:|---:|---|
| baseline | 2.274 | 25.00 | True |
| fold_constants | 2.351 | 25.00 | True |
| fuse_unary | 2.240 | 13.00 | True |
| release_after_last_use | 2.334 | 2.00 | True |
| combined | 2.071 | 2.00 | True |

[Compiler samples](results/compiler.json)

## Measurement boundary

The model benchmark loads the pinned ONNX files and uses the seeded inputs from the model oracle. Whisper has separate encoder and decoder rows. The diffusion row is one conditional denoiser call. The latest comparison uses 3 warmups and 9 timed calls with host inputs and all outputs returned to host memory. Model download, parsing, reference execution and numerical comparison sit outside the timer.

Edge uses the same installed browser for both engines. The runtime takes protobuf-encoded inputs through its WASM API. ONNX Runtime Web receives typed tensors with its WebGPU execution provider selected. Provider-level timing can include host operators. Native PyTorch traces the fixed inputs through PyTorch operations and keeps weights on the GPU. Both runtimes retain inference weights after warmup. Rust also recycles intermediate storage after its last graph use. The comparison measures those public execution paths, including transfer costs.

The harness times one backend at a time on a shared machine. Other workloads can affect these short samples. Each row describes this GPU, model input and program version. They do not measure throughput under load, model quality, cold start, or how long autoregressive generation takes.

Queue submission, buffer lifetime and compute pipelines follow the [WebGPU specification](https://www.w3.org/TR/2026/CRD-webgpu-20261116/).

The [earlier three-sample comparison](results/short-run/) retains the original readings, including the long first timed calls in PyTorch CUDA.

[Native harness](oracle/benchmark.py) · [Browser harness](oracle/benchmark.html) · [PyTorch graph](oracle/torch_graph.py) · [Report generator](scripts/report.py)
