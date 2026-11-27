# Reading the runtime

Start with one MatMul case in the [node runner](../src/bin/conformance.rs). It opens a model, decodes its inputs and asks a backend for all named outputs. The expected output protobufs enter only at comparison time. Following one case through those calls gives the same path that a full model takes.

## From file to result

1. **Decode the interchange format.** The protobuf definitions cover the ONNX fields this loader reads. Initializers become tensors, optional inputs keep their ONNX positions where the operator needs them, and the domain and opset determine how to interpret attributes. Rejecting an unknown attribute matters. Silently ignoring a convolution stride can produce plausible output with the wrong geometry. [Wire format](../src/onnx.rs) · [Graph loading](../src/ir.rs)
2. **Resolve shapes and values.** A tensor owns a shape and a typed flat vector. Strides describe how to read a broadcast operand. The interpreter visits the ordered instruction list and binds output names to concrete tensors. Reshape, slicing, pooling and reduction have their own geometry rules. Training propagates dimensions and small integer shape expressions across the graph. If an intermediate shape depends on an unavailable value, it traces an example batch. Later calls check the specialization. [Shape inference](../src/infer_shape.rs) [Storage and broadcasting](../src/tensor.rs) · [Interpreter](../src/cpu.rs) · [Shape operators](../src/shape.rs)
3. **Generate a compute program.** The GPU executor binds storage buffers to generated WGSL. Shape-specific address expressions turn an output element index into offsets for its operands. This keeps the shaders small and lets unsupported cases report which operation stopped execution. The executor caches compiled pipelines by shader source. A new shape can require a new compilation. The matrix kernel computes a block of outputs per invocation when both dimensions divide evenly into blocks. Shape and index metadata sometimes stays on the host. The conformance report counts passes that required zero GPU dispatches. [Device and transfers](../src/gpu.rs) · [Shader generation](../src/wgsl.rs)
4. **Compile away work.** Known operands can be evaluated once during an execution. A single-use producer can absorb the following unary instruction. Counting readers lets the executor release intermediate buffers after their last consumer. Graph outputs count as readers. Views share storage. When the last view drops, the executor can reuse that exact-sized buffer later in the graph or on the next run. Queue order protects earlier consumers. The inference session holds its immutable weights on the device. Each switch can be run alone on the same graph and compared with the CPU. [Executor](../src/gpu.rs) · [Pass experiment](../src/bin/passes.rs)
5. **Differentiate the same graph.** The reverse traversal starts with a unit adjoint and accumulates contributions under the forward value's name. Broadcasting introduces a reduction in reverse. A shared embedding receives contributions from input lookup and output projection. Most derivatives use forward IR operators. Grouped convolution has dedicated backward kernels. Gather and slice group output positions by source index so repeated picks accumulate. [Index adjoints](../src/adjoint.rs) The trainer retrieves gradients and applies the optimizer to the host weights and moments. That choice costs a transfer on each step. [Reverse pass](../src/autodiff.rs) · [Convolution](../src/conv.rs) · [Optimizer](../src/train.rs)
6. **Cross the browser boundary.** JavaScript owns the text, audio and controls. The WASM module loads the same model and runs the same GPU code. The page implements its own byte-pair tokenizer and log-mel frontend. GPT-2 binds each step’s key/value outputs to the next step’s inputs. Whisper binds its encoder output once for the decoder loop. Both demos read logits back for token selection. Static assets can be served from loopback. The training chart plots the loss returned by each completed update. [WASM interface](../src/browser.rs) · [Demo](../web/demo.js) · [Audio](../web/audio.js) · [Tokenizer](../web/tokenizer.js)
7. **Ask an outside implementation.** The Python scripts under `oracle/` create seeded inputs, call ONNX Runtime or PyTorch, and compare every requested output. Browser automation drives the actual controls. Timings have their own harness because file I/O, reference generation and comparison belong outside a timed inference. [Model oracle](../oracle/models.py) · [Gradient oracle](../oracle/gradients.py) · [Timing harness](../oracle/benchmark.py)

## Questions for a code review

| | Question | Where to check |
|---:|---|---|
| 1 | Can another machine fetch exactly the same node tests? | Check the tag, archive digest and extraction checks in [fetch.py](../scripts/fetch.py). |
| 2 | Does an unknown operator disappear from the score? | Inspect the outcome enum and denominator test in [conformance.rs](../src/bin/conformance.rs). |
| 3 | Could the first dataset pass while a later output is wrong? | Read the synthetic two-dataset regression in [conformance.rs](../src/bin/conformance.rs). |
| 4 | Which comparisons allow error and how are infinities handled? | Inspect the type-specific comparisons in [conformance.rs](../src/bin/conformance.rs). |
| 5 | What happens when a tensor claims the wrong byte count? | Follow raw and repeated-field decoding in [tensor.rs](../src/tensor.rs). |
| 6 | Who checks the ONNX domain, version and inputs? | Follow instruction loading and input validation in [ir.rs](../src/ir.rs). |
| 7 | How does a scalar broadcast without allocating a repeated operand? | Follow broadcast strides and flat offsets in [tensor.rs](../src/tensor.rs). |
| 8 | What shape does a vector times a vector return? | Check vector promotion and the empty-contraction test in [matrix.rs](../src/matrix.rs). |
| 9 | Where do negative slice steps and axes get normalized? | Inspect the start, end and step calculations in [slice.rs](../src/slice.rs). |
| 10 | Can grouped or dilated convolution use the wrong input channel? | Walk the group arithmetic and tap coordinates in [conv.rs](../src/conv.rs). |
| 11 | How is a partial final pooling window averaged? | Trace the valid samples and padded divisor in [pool.rs](../src/pool.rs). |
| 12 | What happens if a GPU buffer exceeds a device limit? | Follow the adapter request and size check in [gpu.rs](../src/gpu.rs). |
| 13 | Does a WebGPU pass always imply shader execution? | Compare per-case dispatch counts in the [runner](../src/bin/conformance.rs) with constant and shape handling in the [executor](../src/gpu.rs). |
| 14 | Why does a model with new token lengths compile more shaders? | Inspect the shape expressions in [wgsl.rs](../src/wgsl.rs) and the pipeline cache in [gpu.rs](../src/gpu.rs). |
| 15 | Could fusion remove a value demanded by another node? | Follow reader counts and output retention in [gpu.rs](../src/gpu.rs). |
| 16 | Can an optimization be correct and still make the program slower? | Compare the rotated trials against their baseline in [passes.rs](../src/bin/passes.rs). |
| 17 | Does GPU arithmetic agree with CPU beyond individual node fixtures? | Follow the seeded graph generator and output checks in [webgpu.rs](../tests/webgpu.rs). |
| 18 | What happens to the derivative of a weight used twice? | Follow adjoint accumulation in [autodiff.rs](../src/autodiff.rs) and the shared-operand case in [gradients.py](../oracle/gradients.py). |
| 19 | Why must a bias gradient sum across the batch? | Inspect the leading and singleton axes selected by `unbroadcast` in [autodiff.rs](../src/autodiff.rs). |
| 20 | Could a bad gradient update half the model? | Inspect validation order and the SGD regression in [train.rs](../src/train.rs). |
| 21 | How can two training runs share dropout, data and starting weights? | Follow exported parameters, story offsets and supplied masks in [tinylm.py](../oracle/tinylm.py). |
| 22 | Does the GPT-2 check include its key/value caches? | Inspect the enumeration over session outputs in [models.py](../oracle/models.py). |
| 23 | Could the speech demo display a canned transcript? | Follow file decoding in [audio.js](../web/audio.js), then the decoder loop in [demo.js](../web/demo.js). |
| 24 | Does the page run on the browser GPU? | Inspect adapter selection and page-driven checks in [demo.py](../oracle/demo.py) and the WASM bindings in [browser.rs](../src/browser.rs). |
| 25 | What is included in a reported inference time? | Follow native transfers in [infer.rs](../src/bin/infer.rs), the fixed-input PyTorch trace in [benchmark.py](../oracle/benchmark.py) and both browser paths in [benchmark.html](../oracle/benchmark.html). |

