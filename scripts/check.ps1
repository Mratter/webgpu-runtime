param([switch]$All)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $cargo = (Get-Command cargo -ErrorAction SilentlyContinue).Source
    if (-not $cargo) { $cargo = Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe' }
    & python scripts/fetch.py
    if ($LASTEXITCODE) { throw 'Fixture verification failed' }
    & $cargo build --locked -j 6
    if ($LASTEXITCODE) { throw 'Build failed' }
    $testLog = @(& $cargo test --locked -j 6 -- --test-threads=6 | Tee-Object -Variable testLines)
    $testExit = $LASTEXITCODE
    $testLog | Write-Output
    $suites = @($testLines | Select-String '^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;')
    if (!$suites.Count) { throw 'Cargo produced no test totals' }
    $counts = [ordered]@{ passed = 0; failed = 0; ignored = 0 }
    foreach ($suite in $suites) {
        $counts.passed += [int]$suite.Matches[0].Groups[1].Value
        $counts.failed += [int]$suite.Matches[0].Groups[2].Value
        $counts.ignored += [int]$suite.Matches[0].Groups[3].Value
    }
    $counts['cases'] = @($testLines | Sort-Object | Select-String '^test (.+) \.\.\. (ok|FAILED|ignored.*)$' | ForEach-Object {
        [ordered]@{ name = $_.Matches[0].Groups[1].Value; outcome = $_.Matches[0].Groups[2].Value }
    })
    $counts | ConvertTo-Json -Depth 4 | Set-Content results/tests.json -Encoding ascii
    if ($testExit) { throw 'Tests failed' }
    $pin = Get-Content -Raw scripts/onnx.json | ConvertFrom-Json
    & $cargo run --quiet --locked --bin conformance -- "vendor/node-$($pin.tag)" results
    $suiteExit = $LASTEXITCODE
    if ($All) {
        & python scripts/full_check.py $cargo
        if ($LASTEXITCODE) { throw 'One or more extended checks failed. See results/.' }
    }
    if (Test-Path results/compiler.json) {
        & python scripts/report.py
        if ($LASTEXITCODE) { throw 'Result table generation failed' }
    }
    if ($suiteExit) { throw 'Conformance run failed. Inspect results/conformance.json.' }
} finally {
    Pop-Location
}
