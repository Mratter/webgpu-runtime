Matplotlib renders the saved TinyLM loss and error curves in the Python oracle environment.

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


## Oracle and demo tools

PyTorch produces gradient fixtures and the TinyLM baseline. The CUDA timing harness maps the pinned graphs to PyTorch operations and traces fixed inputs. ONNX loads or writes oracle protobufs. ONNX Runtime CPU supplies expected model tensors. ONNX Runtime Web supplies the browser speed comparison. NumPy creates seeded arrays and packs input tensors. Playwright opens Edge and reads outputs from the page. The browser uses standard Web Audio, text codecs, fetch and WebGPU APIs. The server and report generator use the Python standard library. These tools run outside the Rust runtime.

## Locked Rust packages

Cargo resolves different backends for different targets. The table includes target-specific and build-time packages from the complete lockfile. Each entry gives the crate's stated purpose and a dependency that brings it into the build.

| Package | Purpose | Required by |
|---|---|---|
| android_system_properties 0.1.6 | Minimal Android system properties wrapper | wgpu-hal |
| anyhow 1.0.105 | Flexible concrete Error type built on std::error::Error | prost-derive |
| arrayvec 0.7.8 | A vector with fixed capacity, backed by an array (it can be stored on the stack too) | naga, wgpu, wgpu-core and others |
| ash 0.38.0+1.3.281 | Vulkan bindings for Rust | wgpu-hal |
| autocfg 1.5.1 | Automatic cfg for Rust compiler features | num-traits |
| bit-set 0.8.0 | A set of bits | naga, wgpu-core |
| bit-vec 0.8.0 | A vector of bits | bit-set, wgpu-core |
| bitflags 2.13.2 | A macro to generate structures which behave like bitflags | core-graphics-types, gpu-alloc, gpu-alloc-types and others |
| block 0.1.6 | Rust interface for Apple's C language extension of blocks | metal, wgpu-hal |
| bumpalo 3.20.4 | A fast bump allocation arena for Rust | wasm-bindgen-macro-support |
| bytemuck 1.25.2 | A crate for mucking around with piles of bytes | tensor-runtime, wgpu-hal, wgpu-types |
| bytemuck_derive 1.12.1 | derive proc-macros for `bytemuck` | bytemuck |
| bytes 1.12.2 | Types and traits for working with bytes | prost |
| cfg-if 1.0.5 | A macro to ergonomically define an item depending on a large number of #[cfg] parameters | half, js-sys, libloading and others |
| cfg_aliases 0.2.2 | A tiny utility to help save you a lot of effort with long winded `#[cfg()]` checks | naga, wgpu, wgpu-core and others |
| codespan-reporting 0.12.0 | Beautiful diagnostic reporting for text-based programming languages | naga |
| core-foundation 0.10.1 | Bindings to Core Foundation for macOS | core-graphics-types |
| core-foundation-sys 0.8.7 | Bindings to Core Foundation for macOS | core-foundation |
| core-graphics-types 0.2.0 | Bindings for some fundamental Core Graphics types | metal, wgpu-hal |
| crunchy 0.2.4 | Crunchy unroller: deterministically unroll constant loops | half |
| document-features 0.2.12 | Extract documentation for the feature flags from comments in Cargo.toml | wgpu, wgpu-core |
| either 1.19.0 | The enum `Either` with variants `Left` and `Right` is a general purpose sum type with two cases | itertools |
| equivalent 1.0.3 | Traits for key comparison in maps | indexmap |
| foldhash 0.1.5 | A fast, non-cryptographic, minimally DoS-resistant hashing algorithm | hashbrown |
| foreign-types 0.5.0 | A framework for Rust wrappers over C APIs | metal |
| foreign-types-macros 0.2.4 | An internal crate used by foreign-types | foreign-types |
| foreign-types-shared 0.3.1 | An internal crate used by foreign-types | foreign-types |
| futures-channel 0.3.34 | Channels for asynchronous communication using futures-rs | tensor-runtime |
| futures-core 0.3.34 | The core traits and types in for the `futures` library | futures-channel, futures-util |
| futures-task 0.3.34 | Tools for working with tasks | futures-util |
| futures-util 0.3.34 | Common utilities and extension traits for the futures-rs library | js-sys |
| gpu-alloc 0.6.2 | Implementation agnostic memory allocator for Vulkan like APIs | wgpu-hal |
| gpu-alloc-types 0.3.1 | Core types of gpu-alloc crate | gpu-alloc |
| gpu-descriptor 0.3.2 | Implementation agnostic descriptor allocator for Vulkan like APIs | wgpu-hal |
| gpu-descriptor-types 0.2.0 | Core types of gpu-descriptor crate | gpu-descriptor |
| half 2.7.1 | Half-precision floating point f16 and bf16 types for Rust implementing the IEEE 754-2008 standard binary16 and bfloat16 types | tensor-runtime, naga |
| hashbrown 0.15.5 | A Rust port of Google's SwissTable hash map | gpu-descriptor, naga, wgpu and others |
| hashbrown 0.17.2 | A Rust port of Google's SwissTable hash map | indexmap |
| hexf-parse 0.2.1 | Parses hexadecimal floats (see also hexf) | naga |
| indexmap 2.14.2 | A hash table with consistent order and fast iteration | naga, wgpu-core |
| itertools 0.15.0 | Extra iterator adaptors, iterator methods, free functions, and macros | prost-derive |
| itoa 1.0.19 | Fast integer primitive to string conversion | serde_json |
| js-sys 0.3.107 | Bindings for all JS global objects and functions in all JS environments like Node.js and browsers, built on `#[wasm_bindgen]` using the `wasm-bindgen` crate | tensor-runtime, wasm-bindgen-futures, web-sys and others |
| libc 0.2.191 | Raw FFI bindings to platform libraries like libc | android_system_properties, core-foundation, core-graphics-types and others |
| libloading 0.8.9 | Bindings around the platform's dynamic library loading primitives with greatly improved memory safety | ash, wgpu-hal |
| libm 0.2.16 | libm in pure Rust | tensor-runtime, naga, num-traits |
| litrs 1.1.0 | Parse and inspect Rust literals (i.e | document-features |
| lock_api 0.4.14 | Wrappers to create fully-featured Mutex and RwLock types | parking_lot |
| log 0.4.35 | A lightweight logging facade for Rust | metal, naga, wgpu and others |
| malloc_buf 0.0.6 | Structs for handling malloc'd memory passed to Rust | objc |
| memchr 2.8.3 | Provides extremely fast (uses SIMD on x86_64, aarch64 and wasm32) routines for 1, 2 or 3 byte search and single substring search | serde_json |
| metal 0.32.0 | Rust bindings for Metal | wgpu-hal |
| naga 26.0.0 | Shader translator and validator | wgpu, wgpu-core, wgpu-hal |
| num-traits 0.2.19 | Numeric traits for generic mathematics | half, naga, ordered-float |
| objc 0.2.7 | Objective-C Runtime bindings and wrapper for Rust | metal, wgpu-hal |
| once_cell 1.21.4 | Single assignment cells and lazy values | naga, wgpu-core |
| ordered-float 5.0.0 | Wrappers for total ordering on floats | wgpu-hal |
| parking_lot 0.12.5 | More compact and efficient implementations of the standard synchronization primitives | wgpu-core, wgpu-hal |
| parking_lot_core 0.9.12 | An advanced API for creating custom synchronization primitives | parking_lot |
| paste 1.0.15 | Macros for all your token pasting needs | metal |
| pin-project-lite 0.2.18 | A lightweight version of pin-project written with declarative macros | futures-util, tokio |
| pollster 0.4.0 | Synchronously block the thread until a future completes | tensor-runtime |
| portable-atomic 1.15.0 | Portable atomic types including support for 128-bit atomics, atomic float, etc | portable-atomic-util, wgpu, wgpu-core and others |
| portable-atomic-util 0.2.8 | Synchronization primitives built with portable-atomic | wgpu-hal |
| proc-macro2 1.0.107 | A substitute implementation of the compiler's `proc_macro` API to decouple token-based libraries from the procedural macro use case | bytemuck_derive, foreign-types-macros, prost-derive and others |
| profiling 1.0.18 | This crate provides a very thin abstraction over other profiler crates | wgpu, wgpu-core, wgpu-hal |
| prost 0.14.6 | A Protocol Buffers implementation for the Rust Language | tensor-runtime |
| prost-derive 0.14.6 | Generate encoding and decoding implementations for Prost annotated types | prost |
| quote 1.0.47 | Quasi-quoting macro quote!(...) | bytemuck_derive, foreign-types-macros, prost-derive and others |
| raw-window-handle 0.6.2 | Interoperability library for Rust Windowing applications | wgpu, wgpu-core, wgpu-hal |
| redox_syscall 0.5.18 | A Rust library to access raw Redox system calls | parking_lot_core |
| renderdoc-sys 1.1.0 | Low-level bindings to the RenderDoc API | wgpu-hal |
| rustc-hash 1.1.0 | speed, non-cryptographic hash used in rustc | naga, wgpu-core |
| rustversion 1.0.23 | Conditional compilation according to rustc compiler version | wasm-bindgen |
| scopeguard 1.2.0 | A RAII scope guard that will run a given closure when it goes out of scope, even if the code between panics (assuming unwinding panic) | lock_api |
| serde 1.0.229 | A generic serialization/deserialization framework | tensor-runtime, codespan-reporting, serde_json |
| serde_core 1.0.229 | Serde traits only, with no support for derive -- use the `serde` crate instead | bitflags, serde, serde_json |
| serde_derive 1.0.229 | Macros 1.1 implementation of #[derive(Serialize, Deserialize)] | serde, serde_core |
| serde_json 1.0.154 | A JSON serialization file format | tensor-runtime |
| slab 0.4.12 | Pre-allocated storage for a uniform data type | futures-util |
| smallvec 1.16.6 | 'Small vector' optimization: store up to a small number of items on the stack | parking_lot_core, wgpu, wgpu-core and others |
| spirv 0.3.0+sdk-1.3.268.0 | Rust definition of SPIR-V structs and enums | naga |
| static_assertions 1.1.0 | Compile-time assertions to ensure that invariants are met | wgpu |
| syn 2.0.119 | Parser for Rust source code | prost-derive, windows-implement, windows-interface and others |
| syn 3.0.10 | Parser for Rust source code | bytemuck_derive, foreign-types-macros, serde_derive and others |
| termcolor 1.4.1 | A simple cross platform library for writing colored text to a terminal | codespan-reporting |
| thiserror 2.0.21 | derive(Error) | naga, wgpu-core, wgpu-hal and others |
| thiserror-impl 2.0.21 | Implementation detail of the `thiserror` crate | thiserror |
| tokio 1.54.1 | An event-driven, non-blocking I/O platform for writing asynchronous I/O backed applications | wasm-bindgen-futures |
| unicode-ident 1.0.27 | Determine whether characters have the XID_Start or XID_Continue properties according to Unicode Standard Annex #31 | naga, proc-macro2, syn and others |
| unicode-width 0.2.3 | Determine displayed width of `char` and `str` types according to Unicode Standard Annex #11 rules | codespan-reporting |
| wasm-bindgen 0.2.130 | Easy support for interacting between JS and Rust | tensor-runtime, js-sys, wasm-bindgen-futures and others |
| wasm-bindgen-futures 0.4.80 | Bridging the gap between Rust Futures and JavaScript Promises | tensor-runtime, wgpu |
| wasm-bindgen-macro 0.2.130 | Definition of the `#[wasm_bindgen]` attribute, an internal dependency | wasm-bindgen |
| wasm-bindgen-macro-support 0.2.130 | Implementation APIs for the `#[wasm_bindgen]` attribute | wasm-bindgen-macro |
| wasm-bindgen-shared 0.2.130 | Shared support between wasm-bindgen and wasm-bindgen cli, an internal dependency | wasm-bindgen, wasm-bindgen-macro-support |
| web-sys 0.3.107 | Bindings for all Web APIs, a procedurally generated crate from WebIDL | wgpu, wgpu-types |
| wgpu 26.0.1 | Cross-platform, safe, pure-rust graphics API | tensor-runtime |
| wgpu-core 26.0.1 | Core implementation logic of wgpu, the cross-platform, safe, pure-rust graphics API | wgpu |
| wgpu-core-deps-apple 26.0.0 | Feature unification helper crate for Apple platforms | wgpu-core |
| wgpu-core-deps-windows-linux-android 26.0.0 | Feature unification helper crate for the Windows/Linux/Android platforms | wgpu-core |
| wgpu-hal 26.0.6 | Hardware abstraction layer for wgpu, the cross-platform, safe, pure-rust graphics API | wgpu, wgpu-core, wgpu-core-deps-apple and others |
| wgpu-types 26.0.0 | Common types and utilities for wgpu, the cross-platform, safe, pure-rust graphics API | wgpu, wgpu-core, wgpu-hal |
| winapi-util 0.1.11 | A dumping ground for high level safe wrappers over windows-sys | termcolor |
| windows 0.58.0 | Rust for Windows | wgpu-hal |
| windows-core 0.58.0 | Rust for Windows | windows |
| windows-implement 0.58.0 | The implement macro for the windows crate | windows-core |
| windows-interface 0.58.0 | The interface macro for the windows crate | windows-core |
| windows-link 0.2.1 | Linking for Windows | libloading, parking_lot_core, windows-sys |
| windows-result 0.2.0 | Windows error handling | windows-core, windows-strings |
| windows-strings 0.1.0 | Rust for Windows | windows-core |
| windows-sys 0.61.2 | Rust for Windows | winapi-util |
| windows-targets 0.52.6 | Import libs for Windows | windows, windows-core, windows-result and others |
| windows_aarch64_gnullvm 0.52.6 | Import lib for Windows | windows-targets |
| windows_aarch64_msvc 0.52.6 | Import lib for Windows | windows-targets |
| windows_i686_gnu 0.52.6 | Import lib for Windows | windows-targets |
| windows_i686_gnullvm 0.52.6 | Import lib for Windows | windows-targets |
| windows_i686_msvc 0.52.6 | Import lib for Windows | windows-targets |
| windows_x86_64_gnu 0.52.6 | Import lib for Windows | windows-targets |
| windows_x86_64_gnullvm 0.52.6 | Import lib for Windows | windows-targets |
| windows_x86_64_msvc 0.52.6 | Import lib for Windows | windows-targets |
| zerocopy 0.8.66 | Zerocopy makes zero-cost memory manipulation effortless | half |
| zerocopy-derive 0.8.66 | Custom derive for traits from the zerocopy crate | zerocopy |
| zmij 1.0.23 | A double-to-string conversion algorithm based on Schubfach and xjb | serde_json |
