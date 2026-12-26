# Reproducible end-to-end deep_v11 training, variant bank, E2E benchmark & acceptance pipeline
$ErrorActionPreference = "Stop"
$Py = ".venv\Scripts\python.exe"

Write-Host "[1/5] Building & verifying v11 multi-archetype SFZ variant bank..."
& $Py scripts\build_v11_variants.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/5] Extracting leak-free stem-artifact domain augmentation cache..."
& $Py scripts\build_v11_aug_cache.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/5] Running deep_v11 5-fold CV + production training + single-file ONNX export..."
& $Py scripts\train_deep_v11.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/5] Running 7-song / 10-stem E2E audio benchmark + production build..."
& $Py scripts\verify_v11_e2e.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[5/5] Running full final_acceptance.py gate..."
& $Py scripts\final_acceptance.py --song "韦礼安 - 女孩"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "deep_v11 pipeline completed successfully."
