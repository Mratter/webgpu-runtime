# Inference and compiler timings

Times are median wall-clock milliseconds on the local GPU. A factor above one means this runtime took longer. The raw files contain every timed sample and the checks against ONNX Runtime CPU.

## Edge

| Model file | Runtime ms | ONNX Runtime Web ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 115.40 | 19.10 | 6.04× |
| gpt2/model.onnx | 557.10 | 96.80 | 5.76× |
| whisper-tiny/encoder_model.onnx | 553.40 | 218.40 | 2.53× |
| whisper-tiny/decoder_model.onnx | 270.40 | 103.80 | 2.61× |
| monodiffuse/mnist_conditional_fp32.onnx | 19.20 | 7.50 | 2.56× |

[runtime samples](results/speed-runtime.json) · [ort-webgpu samples](results/speed-ort-webgpu.json)

## Native

| Model file | Runtime ms | PyTorch CUDA ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 138.11 | 10.95 | 12.62× |
| gpt2/model.onnx | 315.05 | 26.89 | 11.71× |
| whisper-tiny/encoder_model.onnx | 632.16 | 56.04 | 11.28× |
| whisper-tiny/decoder_model.onnx | 171.00 | 20.13 | 8.50× |
| monodiffuse/mnist_conditional_fp32.onnx | 10.20 | 7.77 | 1.31× |

[runtime-native samples](results/speed-runtime-native.json) · [pytorch-cuda samples](results/speed-pytorch-cuda.json)

## Compiler passes

wgpu identified NVIDIA GeForce RTX 3050 (Vulkan, DiscreteGpu). The graph has 25 nodes and an input shape of [512, 512]. Each trial rotates which variant runs first. Each output is compared elementwise with the CPU reference. Peak graph storage counts distinct live buffers, including the new output before the inputs are released. Driver scratch space, shader temporaries and staging buffers fall outside this count.

| Enabled passes | Median ms | Peak graph buffers, MiB | Exact CPU match |
|---|---:|---:|---|
| baseline | 3.729 | 25.00 | True |
| fold_constants | 3.968 | 25.00 | True |
| fuse_unary | 2.383 | 13.00 | True |
| release_after_last_use | 3.226 | 2.00 | True |
| combined | 2.767 | 2.00 | True |

[Compiler samples](results/compiler.json)

## Measurement boundary

The model benchmark loads the pinned ONNX files and uses the seeded inputs from the model oracle. Whisper has separate encoder and decoder rows. The diffusion row is one conditional denoiser call. Each backend warms up once, then times three calls with host inputs and all outputs returned to host memory. Model download, parsing, reference execution and numerical comparison sit outside the timer.

Edge uses the same installed browser for both engines. The runtime takes protobuf-encoded inputs through its WASM API. ONNX Runtime Web receives typed tensors with its WebGPU execution provider selected. Provider-level timing can include host operators. Native PyTorch traces the fixed inputs through PyTorch operations and keeps weights on the GPU. The Rust executor uploads initializers on each call. The comparison measures those public execution paths, including transfer costs.

The harness times one backend at a time on a shared machine. Other workloads can affect these short samples. Each row describes this GPU, model input and program version. They do not measure throughput under load, model quality, cold start, or how long autoregressive generation takes.

[Native harness](oracle/benchmark.py) · [Browser harness](oracle/benchmark.html) · [PyTorch graph](oracle/torch_graph.py) · [Report generator](scripts/report.py)
