$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $cargo = Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe'
    & $cargo build --release --lib --locked --target wasm32-unknown-unknown -j 6
    if ($LASTEXITCODE) { throw 'WASM build failed' }
    $cli = Get-Command wasm-bindgen -ErrorAction SilentlyContinue
    if ($cli) { $bindgen = $cli.Source }
    else { $bindgen = (Get-ChildItem vendor/wasm-bindgen-*/wasm-bindgen.exe | Select-Object -First 1).FullName }
    if (!$bindgen) { throw 'Install wasm-bindgen-cli matching Cargo.lock or extract its official release under vendor/' }
    & $bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/tensor_runtime.wasm
    if ($LASTEXITCODE) { throw 'WASM browser bindings failed' }
    $pin = Get-Content scripts/onnx.json -Raw | ConvertFrom-Json
    $fixture = "vendor/node-$($pin.tag)/test_matmul_2d"
    New-Item -ItemType Directory -Force web/fixtures | Out-Null
    Copy-Item "$fixture/model.onnx","$fixture/test_data_set_0/input_0.pb","$fixture/test_data_set_0/input_1.pb" web/fixtures -Force
} finally { Pop-Location }
