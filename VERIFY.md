# Verification Protocol (`< 30 s` Skeptic Audit)

Every claim in [README.md](README.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) is locally reproducible without Docker or proprietary datasets.

## 1. One-Command Verification (`~23 s` on CPU)

```bash
./start.sh && ./start.sh verify
```

`./start.sh` bootstraps a local `uv` environment (`Python >=3.11,<3.14`), builds the native Rust PyO3 wheel (`maturin develop --release`) and C ABI (`cargo build --release -p gnco-cabi`), and runs the full local test suite.

`./start.sh verify` executes three sequential gates in `< 30 s` on a standard laptop CPU:

1. **Rust Core Invariants:** `cargo test --workspace --quiet` (`9/9` tests: `NaN`/`Inf`/subnormal/Blue-scaling safety, compact Gram algebra, relativistic ledger bounds).
2. **Formal Proofs, Fuzzing & Non-Local Tunneling:** `pytest tests/test_symbolic_proofs.py tests/test_formal_proofs_v2.py tests/test_tunneling.py -q` (8 machine-verified SymPy theorems, 50-case random $O(8)$ rotation & $[10^{-6}, 10^6]$ scale fuzzing, and 5-regime GS-4 zero-regression ablation).
3. **36 Official External CPU Benchmarks (`zero_posthoc_offset = true`):**
   - **COCO/BBOB** (`cocoex 2.8.4`, 24 C-compiled functions, $d=10$, 5 instances, 120 evals, central FD).
   - **UCI ML** (`scikit-learn`, `digits` & `breast_cancer`, 2-layer `tanh` MLP, 5 stratified 80/20 seeds, 80 evals).
   - **Moré–Garbow–Hillstrom (1981)** (ACM TOMS 566, 10 classics, analytic gradients, 100 evals).
   - Writes raw JSON verbatim to [`benchmarks/results/external_cpu_verified.json`](benchmarks/results/external_cpu_verified.json).

## 2. Full Test Suite, Parity & GPU / Colab Verification

```bash
# Full Python test suite (Rust/Python parity, PyTorch, JAX, SciPy, DLPack, distributed, interop)
uv run --no-sync pytest tests/ -k "not cec2013" -q

# Internal 16-problem stress suite + 5-regime GS-4 ablation
uv run --no-sync gnco-1m bench --suite all --device auto --seed 42

# Hardware parity (Triton vs Torch FP32/BF16, Split CUDA Graph, JAX zero host callbacks,
# 1M/10M/50M scaling, and 3.30M stochastic Mini-GPT FP32 + INT8)
uv run --no-sync gnco-1m verify-hw --scales 1e6,1e7,5e7 --iters 20 --mini-gpt
```

On CPU-only machines, `gnco-1m verify-hw` verifies CPU/JAX parity and the local Mini-GPT smoke benchmark. For live NVIDIA L4 GPU reproducibility, run [`colab/gnco_1m_colab_verify.ipynb`](colab/gnco_1m_colab_verify.ipynb) (reference output committed in [`benchmarks/results/live_nvidia_l4.json`](benchmarks/results/live_nvidia_l4.json)).

## 3. Lint, Static Typing & Line-Budget Gates

```bash
uv run --no-sync ruff check python/ tests/
uv run --no-sync mypy python/gnco_1m
```

Repository modularity gates enforce `<= 135` lines per source module (`python/gnco_1m/**`, `crates/**/*.rs`) and `<= 150` lines per test file (`tests/**`):

```bash
python3 -c '
import pathlib
bad_src = [f"{p}:{len(p.read_text().splitlines())}" for p in list(pathlib.Path("python/gnco_1m").rglob("*.py")) + list(pathlib.Path("crates").rglob("*.rs")) if len(p.read_text().splitlines()) > 135]
bad_tst = [f"{p}:{len(p.read_text().splitlines())}" for p in pathlib.Path("tests").rglob("*.py") if len(p.read_text().splitlines()) > 150]
assert not bad_src and not bad_tst, f"Line budget exceeded: src={bad_src} tst={bad_tst}"
print("PASS: all source (<=135L) and test (<=150L) files within line budget")
'
```

## 4. Expected Verification Criteria

| Check | Expected Pass Threshold | Reference Artifact |
| :--- | :--- | :--- |
| `cargo test --workspace` | `9/9` passed, `0` warnings | Local / 4-OS CI |
| `pytest tests/ -k "not cec2013"` | `100%` pass (platform-optional GPU/distributed skipped only if unavailable) | Local / 4-OS CI |
| `external-bench` (`bbob,uci,mgh`) | `9/10` MGH `#1`, `>= 96%` UCI `digits`, `9/24` BBOB `#1` (`17/24` vs AdamW) | [`external_cpu_verified.json`](benchmarks/results/external_cpu_verified.json) |
| `verify-hw` (NVIDIA L4) | `FP32 max_err < 1e-4`, `BF16 mean_err < 1e-3`, `228.94 GB/s` @ 50M, Mini-GPT `#1` val | [`live_nvidia_l4.json`](benchmarks/results/live_nvidia_l4.json) |
| `ruff` + `mypy` | `0` lint errors, `0` type errors | Local / 4-OS CI |
