#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ "${1:-}" = "verify" ]; then
  T0=$(uv run --no-sync python -c 'import time; print(time.perf_counter())')
  echo "================================================================="
  echo "[GNCO-1M] One-Command Skeptic Verification (./start.sh verify)"
  echo "================================================================="
  echo "[1/3] Rust Core Tests (cargo test --workspace --quiet)..."
  cargo test --workspace --quiet
  echo "      PASS: Rust core invariants"

  echo "[2/3] SymPy Formal Proofs (v1 + v2) + 50-Case Fuzzing + Non-Local Tunneling..."
  uv run --no-sync pytest \
    tests/test_symbolic_proofs.py \
    tests/test_formal_proofs_v2.py \
    tests/test_nonlocal_tunneling_gs4.py -q
  echo "      PASS: Formal proofs + fuzzing + 5-regime GS-4"

  echo "[3/3] Official External CPU Benchmarks (COCO/BBOB 24 + UCI 2 + MGH 10)..."
  mkdir -p benchmarks/results
  uv run --no-sync gnco-1m external-bench \
    --suites bbob,uci,mgh \
    --output benchmarks/results/external_cpu_verified.json

  ELAPSED=$(uv run --no-sync python -c "import time; print(f'{time.perf_counter() - float($T0):.2f}')")
  echo "================================================================="
  echo "[GNCO-1M] VERIFY RESULT: PASS (wall-clock: ${ELAPSED}s)"
  echo "          Report saved: benchmarks/results/external_cpu_verified.json"
  echo "================================================================="
  exit 0
fi

echo "[GNCO-1M] Bootstrapping local uv environment (Python >=3.11, 0% Docker)..."
if [ ! -d ".venv" ]; then
  uv venv --python ">=3.11,<3.14" .venv
fi
uv pip install --python .venv/bin/python -q numpy scipy sympy maturin pytest ruff mypy coco-experiment scikit-learn

echo "[GNCO-1M] Building native Rust core (PyO3 wheel + libgnco C ABI)..."
VIRTUAL_ENV="$ROOT/.venv" .venv/bin/maturin develop --release
cargo build --release -p gnco-cabi

if [ -x "$ROOT/cpp/cec2013_bridge/build.sh" ]; then
  if [ -n "${CEC2013_SRC_DIR:-}" ] && [ -d "${CEC2013_SRC_DIR}" ]; then
    echo "[GNCO-1M] Building thin C++ CEC 2013 LSGO bridge from CEC2013_SRC_DIR..."
    "$ROOT/cpp/cec2013_bridge/build.sh"
  elif [ -d "$ROOT/../dmolina_cec2013lsgo" ] || [ -d "$ROOT/cpp/dmolina_cec2013lsgo" ]; then
    echo "[GNCO-1M] Building thin C++ CEC 2013 LSGO bridge..."
    "$ROOT/cpp/cec2013_bridge/build.sh"
  else
    echo "[GNCO-1M] Optional external dmolina_cec2013lsgo not found; skipping CEC 2013 C++ bridge."
  fi
fi

echo "[GNCO-1M] Running complete deterministic verification suite..."
.venv/bin/pytest tests/
echo "[GNCO-1M] Ready! Run: ./start.sh verify"
