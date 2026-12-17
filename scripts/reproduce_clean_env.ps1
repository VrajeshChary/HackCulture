# Clean-environment verification & reproduction script for LabelDose (Windows PowerShell 5.1)
param(
    [switch]$RunEvalDryCheck
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvPytest = Join-Path $RepoRoot ".venv\Scripts\pytest.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing isolated environment at $VenvPython. Create .venv and run pip install -r requirements.txt and pip install -e . first."
    exit 1
}

$env:HF_HUB_DISABLE_XET = "1"
Push-Location $RepoRoot

try {
    Write-Host "[1/5] Checking Python package imports (six, kaggle, huggingface_hub, labeldose)..."
    & $VenvPython -c "import six, kaggle, huggingface_hub, torch, transformers, peft, labeldose; print('Imports OK | torch=' + torch.__version__ + ' | cuda=' + str(torch.cuda.is_available()))"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[2/5] Verifying split SHA-256 hashes against data/manifests/split_manifest.json..."
    $HashCheckScript = @'
import hashlib, json
from pathlib import Path

manifest = json.loads(Path("data/manifests/split_manifest.json").read_text(encoding="utf-8"))
for name, info in manifest["splits"].items():
    digest = hashlib.sha256(Path(info["file"]).read_bytes()).hexdigest()
    assert digest == info["sha256"], f"SHA-256 mismatch on {name}: {digest} != {info['sha256']}"
print("All 4 split SHA-256 hashes verified.")
'@
    $HashCheckScript | & $VenvPython -
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[3/5] Running unit scorer tests (tests/test_scorer.py)..."
    & $VenvPytest tests\test_scorer.py -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[4/5] Verifying release report reconciliation..."
    & $VenvPython scripts\generate_release_report.py --verify-reconciliation
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[5/5] Running release dry-run verification..."
    & $VenvPython scripts\verify_published_releases.py --dry-run
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host ""
    Write-Host "Clean-env verification PASSED."
    Write-Host "To reproduce the validation benchmark:"
    Write-Host "  .\.venv\Scripts\python.exe -m labeldose.eval.run_benchmark --splits val --conditions simple_domain_method well_prompted_base"
    if ($RunEvalDryCheck) {
        & $VenvPython -m labeldose.eval.run_benchmark --help
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
finally {
    Pop-Location
}
