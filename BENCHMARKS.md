# Inference and compiler timings

Times are median wall-clock milliseconds on the local GPU. A factor above one means this runtime took longer. The raw files contain every timed sample and the checks against ONNX Runtime CPU.

## Edge

| Model file | Runtime ms | ONNX Runtime Web ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 117.60 | 10.80 | 10.89× |
| gpt2/model.onnx | 766.00 | 102.90 | 7.44× |
| whisper-tiny/encoder_model.onnx | 442.80 | 213.30 | 2.08× |
| whisper-tiny/decoder_model.onnx | 242.80 | 99.10 | 2.45× |
| monodiffuse/mnist_conditional_fp32.onnx | 21.50 | 9.30 | 2.31× |

[runtime samples](results/speed-runtime.json) · [ort-webgpu samples](results/speed-ort-webgpu.json)

## Native

| Model file | Runtime ms | PyTorch CUDA ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 143.12 | 50.86 | 2.81× |
| gpt2/model.onnx | 330.68 | 43.61 | 7.58× |
| whisper-tiny/encoder_model.onnx | 662.75 | 41.25 | 16.07× |
| whisper-tiny/decoder_model.onnx | 175.81 | 28.61 | 6.14× |
| monodiffuse/mnist_conditional_fp32.onnx | 10.26 | 3.26 | 3.15× |

[runtime-native samples](results/speed-runtime-native.json) · [pytorch-cuda samples](results/speed-pytorch-cuda.json)

## Compiler passes

wgpu identified NVIDIA GeForce RTX 3050 (Vulkan, DiscreteGpu). The graph has 25 nodes and an input shape of [512, 512]. Each trial rotates which variant runs first. Each output is compared elementwise with the CPU reference. Peak graph storage counts distinct live buffers, including the new output before the inputs are released. Driver scratch space, shader temporaries and staging buffers fall outside this count.

| Enabled passes | Median ms | Peak graph buffers, MiB | Exact CPU match |
|---|---:|---:|---|
| baseline | 4.358 | 25.00 | True |
| fold_constants | 4.531 | 25.00 | True |
| fuse_unary | 2.899 | 13.00 | True |
| release_after_last_use | 3.589 | 2.00 | True |
| combined | 2.846 | 2.00 | True |

[Compiler samples](results/compiler.json)

## Measurement boundary

The model benchmark loads the pinned ONNX files and uses the seeded inputs from the model oracle. Whisper has separate encoder and decoder rows. The diffusion row is one conditional denoiser call. Each backend warms up once, then times three calls with host inputs and all outputs returned to host memory. Model download, parsing, reference execution and numerical comparison sit outside the timer.

Edge uses the same installed browser for both engines. The runtime takes protobuf-encoded inputs through its WASM API. ONNX Runtime Web receives typed tensors with its WebGPU execution provider selected. Provider-level timing can include host operators. Native PyTorch traces the fixed inputs through PyTorch operations and keeps weights on the GPU. The Rust executor uploads initializers on each call. The comparison measures those public execution paths, including transfer costs.

The harness times one backend at a time on a shared machine. Other workloads can affect these short samples. Each row describes this GPU, model input and program version. They do not measure throughput under load, model quality, cold start, or how long autoregressive generation takes.

[Native harness](oracle/benchmark.py) · [Browser harness](oracle/benchmark.html) · [PyTorch graph](oracle/torch_graph.py) · [Report generator](scripts/report.py)
