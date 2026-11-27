Cargo.lock pins the Rust dependencies. Run `cargo tree --locked` to see which crate brings each one into the build.

| Crates | Use |
|---|---|
| prost, bytes | Decode protobuf fields and read their byte buffers. |
| prost-derive, anyhow, itertools, either | Generate protobuf message implementations. The macro uses these utilities for diagnostics and iteration. |
| serde, serde_core, serde_derive | Serialize case outcomes and summary counts. |
| serde_json, itoa, zmij, memchr | Read the suite pin and write the JSON report. The supporting crates format numbers and scan bytes. |
| proc-macro2, quote, syn, unicode-ident | Parse Rust syntax and generate tokens for the derive macros. |

The check script uses PowerShell, Python 3.11 or newer (standard library), and the Rust MSVC toolchain installed with rustup. The test inputs come from the official ONNX release named in scripts/onnx.json. scripts/fetch.py checks the archive hash and the extracted files on each run.

The `half` crate stores and converts IEEE binary16 values. Numerical kernels live in the runtime. `wgpu` provides native and browser compute devices, the WGSL validator, and native shader translation. `bytemuck` views typed storage as bytes for buffer transfers. `pollster` drives GPU futures in native command-line tools.

Browser bindings use wasm-bindgen, wasm-bindgen-futures and js-sys. futures-channel delivers asynchronous buffer map callbacks. Python model checks under oracle/ use NumPy, ONNX and ONNX Runtime. Python Playwright drives the local Edge installation. Model pins and weight hashes are in scripts/models.json.

The WebGPU device limits control buffer bindings and dispatch dimensions. Shader generation uses storage arrays, compute workgroups and the global invocation ID. [WebGPU](https://www.w3.org/TR/webgpu/) · [WGSL](https://www.w3.org/TR/WGSL/)

libm supplies the scalar error function in CPU GELU expansions.
