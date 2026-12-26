$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'

Write-Host "[1/4] Building 11-seed neutral acoustic & multi-prompt CLAP prototypes..."
& $python -B (Join-Path $root 'scripts\build_v9_profiles_and_cache.py') --profiles-only --n-phrases 8

Write-Host "[2/4] Distilling uncovered verified stems (zero API cost) & caching real trajectories..."
& $python -B (Join-Path $root 'scripts\distill_v9_uncovered.py')
& $python -B (Join-Path $root 'scripts\build_v9_profiles_and_cache.py') --cache-only

Write-Host "[3/4] Running 5-fold song-level CV (v8 vs v9), training student_v9.pt & single-file ONNX..."
& $python -B (Join-Path $root 'scripts\train_deep_v9.py') --distill-epochs 90

Write-Host "[4/4] Running end-to-end audio benchmark & updating production SFZ manifests..."
& $python -B (Join-Path $root 'scripts\verify_v9_e2e.py')
Write-Host "deep_v9 (audio-native) complete: workspace\ai_trainer\models\student_v9.pt"
