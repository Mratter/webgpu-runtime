# Inference and compiler timings

Times are median wall-clock milliseconds on the local GPU. A factor above one means this runtime took longer. The raw files contain every timed sample and the checks against ONNX Runtime CPU.

## Edge

| Model file | Runtime ms | ONNX Runtime Web ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 20.50 | 10.20 | 2.01× |
| gpt2/model.onnx | 19.90 | 67.00 | 0.30× |
| whisper-tiny/encoder_model.onnx | 175.70 | 147.40 | 1.19× |
| whisper-tiny/decoder_model.onnx | 30.90 | 76.30 | 0.40× |
| monodiffuse/mnist_conditional_fp32.onnx | 5.60 | 6.00 | 0.93× |

[runtime samples](results/speed-runtime.json) · [ort-webgpu samples](results/speed-ort-webgpu.json)

## Native

| Model file | Runtime ms | PyTorch CUDA ms | Runtime / comparator |
|---|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 19.28 | 4.92 | 3.92× |
| gpt2/model.onnx | 22.80 | 5.15 | 4.43× |
| whisper-tiny/encoder_model.onnx | 119.85 | 36.31 | 3.30× |
| whisper-tiny/decoder_model.onnx | 24.98 | 8.63 | 2.89× |
| monodiffuse/mnist_conditional_fp32.onnx | 5.07 | 1.67 | 3.03× |

[runtime-native samples](results/speed-runtime-native.json) · [pytorch-cuda samples](results/speed-pytorch-cuda.json)

## Native GPT-2 repeatability

Two additional trials alternate which engine runs first. Each measurement starts a fresh process and uses the same inputs, warmups, repeats and output checks as the main table.

| First engine | Runtime ms | PyTorch CUDA ms | Runtime / CUDA |
|---|---:|---:|---:|
| runtime-native | 20.92 | 5.42 | 3.86× |
| pytorch-cuda | 21.91 | 5.38 | 4.07× |

[Raw repeat samples](results/repeat-gpt2.json) · [Repeat harness](oracle/repeat_native.py)

## Native dispatch, transfers and kernels

Wall-clock medians below use the normal inference path. A separate warmed replay fences each instruction and records host time including submission and waiting. Those serialized times identify expensive operators but do not add up to the normal latency. Scratch allocation counts new buffers requested by the runtime. Output bytes count logical writes, independent of GPU cache behavior.

| Graph | Before ms | Batched reads, resident transposes, split Gemm, blocked conv ms | Tiled kernels and shape cache ms | Final ms | Dispatches before → final | Read maps before → final | Scratch allocated per call, MiB before → final |
|---|---:|---:|---:|---:|---:|---:|---:|
| resnet50/resnet50-v1-12.onnx | 49.13 | 27.05 | 28.56 | 19.79 | 125 → 72 | 1 → 1 | 0.0 → 0.0 |
| gpt2/model.onnx | 77.68 | 26.47 | 25.54 | 21.52 | 573 → 512 | 25 → 1 | 147.2 → 0.0 |
| whisper-tiny/encoder_model.onnx | 155.29 | 143.35 | 134.26 | 118.11 | 198 → 162 | 5 → 1 | 206.0 → 206.0 |
| whisper-tiny/decoder_model.onnx | 56.22 | 29.57 | 27.27 | 24.80 | 297 → 250 | 25 → 1 | 0.0 → 0.0 |
| monodiffuse/mnist_conditional_fp32.onnx | 4.59 | 4.86 | 5.58 | 4.84 | 114 → 91 | 1 → 1 | 0.0 → 0.0 |

[native-profile-before](results/native-profile-before.json) · [native-profile-after](results/native-profile-after.json) · [native-profile-tiled](results/native-profile-tiled.json) · [native-profile-final](results/native-profile-final.json)

GPT-2 used to transpose the immutable embedding matrix on every call and map each decoder output separately. The session now retains the transposed matrix. All outputs that fit in one staging buffer share a map. Short-prompt Gemm divides the contraction into partial sums. ResNet convolutions reuse each input across output filters. Large convolutions and matrix products share tiles through workgroup memory. The final kernels use separate WGSL vector accumulators for each tile, apply inference BatchNormalization as convolution writes its output, fuse consecutive single-use elementwise expressions and reduce long softmax rows across lanes.

[Convolution and BatchNormalization trial](results/conv-batchnorm.json) · [Unrolled tile trial](results/native-profile-unrolled.json) · [Reproduce the final profile](oracle/native_profile.py)

The Whisper encoder returns 208.2 MiB per timed call, including the exported caches. Batching cuts map and queue overhead. The benchmark still copies every byte because it compares every named output.

PyTorch calls CUDA matrix and convolution libraries. This implementation issues shape-specific WGSL dispatches and creates bind groups as it walks the ONNX graph. GPT-2 still runs hundreds of small operations, while ResNet spends most of its serialized operator time inside convolution. These measurements establish the gap on this adapter. They do not establish a lower bound for WebGPU.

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
| resnet50/resnet50-v1-12.onnx | 19.67 | 20.79 | 18.76 | 72 / 174 | 106.6 / 160.6 |
| gpt2/model.onnx | 21.43 | 22.92 | 21.07 | 512 / 656 | 621.9 / 626.6 |
| whisper-tiny/encoder_model.onnx | 118.43 | 120.89 | 143.46 | 162 / 203 | 267.0 / 892.6 |
| whisper-tiny/decoder_model.onnx | 25.82 | 26.29 | 25.54 | 250 / 305 | 193.0 / 246.1 |
| monodiffuse/mnist_conditional_fp32.onnx | 5.27 | 5.61 | 5.16 | 91 / 114 | 0.9 / 3.1 |

[Samples and output errors](results/model-passes.json) · [Pass experiment](oracle/pass_effects.py)

## Compiler passes

wgpu identified NVIDIA GeForce RTX 3050 (Vulkan, DiscreteGpu). The graph has 25 nodes and an input shape of [512, 512]. Each trial rotates which variant runs first. Each output is compared elementwise with the CPU reference. Peak graph storage counts distinct live buffers, including the new output before the inputs are released. Driver scratch space, shader temporaries and staging buffers fall outside this count.

| Enabled passes | Median ms | Peak graph buffers, MiB | Exact CPU match |
|---|---:|---:|---|
| baseline | 1.559 | 25.00 | True |
| fold_constants | 1.631 | 25.00 | True |
| fuse_unary | 1.404 | 2.00 | True |
| release_after_last_use | 1.578 | 2.00 | True |
| combined | 1.373 | 2.00 | True |

[Compiler samples](results/compiler.json)

## Measurement boundary

The model benchmark loads the pinned ONNX files and uses the seeded inputs from the model oracle. Whisper has separate encoder and decoder rows. The diffusion row is one conditional denoiser call. The latest comparison uses 3 warmups and 9 timed calls with host inputs and all outputs returned to host memory. Model download, parsing, reference execution and numerical comparison sit outside the timer.

Edge uses the same installed browser for both engines. The runtime takes protobuf-encoded inputs through its WASM API. ONNX Runtime Web receives typed tensors with its WebGPU execution provider selected. Provider-level timing can include host operators. Native PyTorch traces the fixed inputs through PyTorch operations and keeps weights on the GPU. Both runtimes retain inference weights after warmup. Rust also recycles intermediate storage after its last graph use. The comparison measures those public execution paths, including transfer costs.

The harness times one backend at a time on a shared machine. Other workloads can affect these short samples. Each row describes this GPU, model input and program version. They do not measure throughput under load, model quality, cold start, or how long autoregressive generation takes.

Queue submission, buffer lifetime and compute pipelines follow the [WebGPU specification](https://www.w3.org/TR/2026/CRD-webgpu-20261116/).

The [earlier three-sample comparison](results/short-run/) retains the original readings, including the long first timed calls in PyTorch CUDA.

[Native harness](oracle/benchmark.py) · [Browser harness](oracle/benchmark.html) · [PyTorch graph](oracle/torch_graph.py) · [Report generator](scripts/report.py)

## TinyLM training throughput

Elapsed step time includes batch upload, forward, backward, AdamW and synchronization. The runtime also reads the loss and gradient validity flags. File I/O, batch preparation and chart drawing sit outside the timer. Edge includes decoding the prepared protobufs in WASM. PyTorch uses token IDs and the owner's embedding layer. The ONNX training graph takes one-hot tokens and targets. Each rate includes the first step.

| Engine | Tokens/s across the full loss curve |
|---|---:|
| [Native WebGPU](results/tinylm-native.json) | 2,251.4 |
| [Edge WebGPU](results/browser-tinylm.json) | 2,407.1 |
| [PyTorch CUDA](results/tinylm-cuda.json) | 9,002.5 |

[PyTorch timing harness](oracle/training_speed.py) · [Native](src/bin/train.rs) · [Edge](web/demo.js)
