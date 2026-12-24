param([string]$Command = "")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ($Command -eq "verify") {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Write-Host "[GNCO-1M] One-Command Skeptic Verification (./start.ps1 verify)"
    cargo test --workspace --quiet
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-sync pytest tests/test_symbolic_proofs.py tests/test_formal_proofs_v2.py tests/test_tunneling.py -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    New-Item -ItemType Directory -Force -Path "benchmarks/results" | Out-Null
    uv run --no-sync gnco-1m external-bench --suites bbob,uci,mgh --output benchmarks/results/external_cpu_verified.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $sw.Stop()
    Write-Host ("[GNCO-1M] VERIFY RESULT: PASS (wall-clock: {0:N2}s)" -f $sw.Elapsed.TotalSeconds)
    exit 0
}

Write-Host "[GNCO-1M] Bootstrapping local uv environment (Python >=3.11, 0% Docker)..."
if (-not (Test-Path ".venv")) {
    uv venv --python ">=3.11,<3.14" .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
uv pip install --python .venv/Scripts/python.exe -q numpy scipy sympy maturin pytest ruff mypy coco-experiment scikit-learn
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[GNCO-1M] Building native Rust core (PyO3 wheel + gnco C ABI)..."
$env:VIRTUAL_ENV = Join-Path $Root ".venv"
& .\.venv\Scripts\maturin.exe develop --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo build --release -p gnco-cabi
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[GNCO-1M] Running complete deterministic verification suite..."
& .\.venv\Scripts\pytest.exe tests/
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "[GNCO-1M] Ready! Run: ./start.ps1 verify"
