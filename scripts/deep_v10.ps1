param(
    [switch]$SkipFetch,
    [switch]$SkipCache,
    [switch]$SkipCV,
    [switch]$SkipE2E
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Missing virtualenv python: $Py" }

Push-Location $Root
try {
    if (-not $SkipFetch) {
        Write-Host "[deep_v10] Step 1/5: Fetch, separate, and verify v10 real tracks..."
        & $Py scripts\fetch_v10_tracks.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if (-not $SkipCache) {
        Write-Host "[deep_v10] Step 2/5: Build dual-backbone register profiles & physics cache..."
        & $Py scripts\build_v10_profiles_and_cache.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host "[deep_v10] Step 3/5: Train deep_v10 (5-fold CV + student_v10.pt + single-file ONNX)..."
    $trainArgs = @("scripts\train_deep_v10.py")
    if ($SkipCV) { $trainArgs += "--skip-cv" }
    & $Py @trainArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if (-not $SkipE2E) {
        Write-Host "[deep_v10] Step 4/5: End-to-end sfizz_render + CLAP + LTAS verification..."
        & $Py scripts\verify_v10_e2e.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host "[deep_v10] Step 5/5: Final production acceptance suite..."
        & $Py scripts\final_acceptance.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host "[deep_v10] ALL STAGES COMPLETE."
} finally {
    Pop-Location
}
