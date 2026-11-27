$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $cargo = (Get-Command cargo -ErrorAction SilentlyContinue).Source
    if (-not $cargo) { $cargo = Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe' }
    & python scripts/fetch.py
    if ($LASTEXITCODE) { throw 'Fixture verification failed' }
    & $cargo build --locked -j 6
    if ($LASTEXITCODE) { throw 'Build failed' }
    & $cargo test --locked -j 6 -- --test-threads=6
    if ($LASTEXITCODE) { throw 'Tests failed' }
    $pin = Get-Content -Raw scripts/onnx.json | ConvertFrom-Json
    & $cargo run --quiet --locked --bin conformance -- "vendor/node-$($pin.tag)" results
    if ($LASTEXITCODE) { throw 'Conformance run failed. Inspect results/conformance.json.' }
} finally {
    Pop-Location
}
