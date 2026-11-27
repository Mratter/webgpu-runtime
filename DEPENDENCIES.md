The Rust runtime uses prost and its derive macro to decode protobuf fields. The conformance executable uses serde with derive and serde_json to write its report. Cargo.lock records the exact versions of these crates and their transitive dependencies.

The check script uses PowerShell, Python 3.11 or newer (standard library), and the Rust MSVC toolchain installed with rustup. The test inputs come from the official ONNX release named in scripts/onnx.json. scripts/fetch.py checks the archive hash and the extracted files on each run.
