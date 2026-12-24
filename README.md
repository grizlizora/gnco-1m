# GNCO-1M

[![CI](https://img.shields.io/github/actions/workflow/status/grizlizora/gnco-1m/ci.yml?branch=main&logo=githubactions&logoColor=white&label=CI)](https://github.com/grizlizora/gnco-1m/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/grizlizora/gnco-1m?logo=github&logoColor=white&label=Release)](https://github.com/grizlizora/gnco-1m/releases)
[![Open In Colab](https://img.shields.io/badge/Open_in_Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/grizlizora/gnco-1m/blob/main/colab/gnco_1m_colab_verify.ipynb)
[![L4 50M Roofline](https://img.shields.io/badge/NVIDIA_L4_50M-228.94_GB%2Fs-76B900?logo=nvidia&logoColor=white)](docs/BENCHMARKS.md)
[![Rust](https://img.shields.io/badge/Rust-2021-000000?logo=rust&logoColor=white)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?logo=opensourceinitiative&logoColor=white)](LICENSE)

**TL;DR:** **GNCO-1M** is a drop-in, $O(d)$-memory Rust/PyTorch/Triton/JAX optimizer built to escape local minima, strict saddles, and ill-conditioned valleys in high-dimensional non-convex landscapes ($10^6\text{–}10^9$ parameters) with zero per-problem tuning (`zero_posthoc_offset = true`). On live NVIDIA L4 Mini-GPT training, it beats AdamW and Fair Muon on validation loss while using **2× less optimizer state VRAM than AdamW** in FP32 (**7.8× less** with `state_quant="int8"`).

![GNCO-1M Non-Convex Escape & Verified Benchmarks](docs/assets/gnco-1m-escape.gif)

## Documentation Index

- [**VERIFY.md**](VERIFY.md) — `< 30 s` skeptic verification protocol, full test/parity commands, and lint/line-budget gates.
- [**docs/BENCHMARKS.md**](docs/BENCHMARKS.md) — Complete verified benchmark tables (COCO/BBOB, UCI, MGH-1981, NVIDIA L4 50M & Mini-GPT, CEC 2013 LSGO) and raw JSON links in [`benchmarks/results/`](benchmarks/results/).
- [**docs/INTEGRATION.md**](docs/INTEGRATION.md) — Drop-in PyTorch (`FP32`, `INT8`, `DDP`/`FSDP2`), JAX/Optax, SciPy, DLPack, C ABI, and zero-dependency ecosystem interoperability.
- [**docs/FAQ.md**](docs/FAQ.md) — Engineering Q&A, optimizer comparisons (AdamW, Muon, L-BFGS), and design rationale.
- [**llms.txt**](llms.txt) — Machine-readable project summary, verified numbers, and scope boundaries.
- [**colab/gnco_1m_colab_verify.ipynb**](colab/gnco_1m_colab_verify.ipynb) — 1-click Google Colab NVIDIA L4 / TPU reproducibility notebook.

---

## Architecture

```text
  (x_t, g_t) ──► Landscape Autodetector & Phase Switcher (valley / saddle / basin)
                       │
      ┌────────────────┴────────────────┐
      ▼                                 ▼
  2D Matrices: Batched Remez-3      1D / Full-Batch: Rank-m (m<=6) Signed-Secant
  Polar Preconditioner (bmm/DTensor)  Gram Metric + Non-Local Barrier Tunneling
      └────────────────┬────────────────┘
                       ▼
  Relativistic Zhang–Hager Energy Ledger + Step Hooks ──► FP32 / INT8 State Update
```

- **Landscape Autodetection & Phase Switching:** Classifies local curvature and stagnation online (`autodetector.rs`, `phase_switcher.rs`) to switch between quasi-Newton descent, saddle escape, and non-local barrier tunneling without hand-tuned schedules.
- **Curvature & Escape Operators:** Combines a compact rank-$m$ ($m \le 6$) Byrd–Nocedal–Schnabel signed-secant Gram metric (`signed_secant.rs`) for $O(d)$ full-batch geometry, orientation-normalized batched degree-3 Remez polar orthogonalization (`spectral_remez.rs`) for 2D neural weights, and non-local escape/lifting probes (`fiber_swarm.rs`, `wfr_dpp.rs`).
- **Relativistic Energy Ledger:** Tracks kinetic energy against a Zhang–Hager non-monotone reference (`energy_ledger.rs`) so aggressive barrier crossings stay BIBO-bounded and never diverge on `NaN`/`Inf` gradients.
- **Quantized States & Rollback (`state_quant="int8"` / `reset_state()`):** Stores momentum in blockwise symmetric `INT8` and second moment in `sqrt(v)`-domain `UINT8` with stateless Philox stochastic rounding (`-74.4%` state VRAM vs FP32), while `opt.reset_state()` and zero-sync `opt.last_tau_mat` support safe intervention rollback.

---

## Composable 3-Layer Stack (Zero Hard Dependencies)

`gnco-1m` works standalone and composes cleanly via duck-typed protocols in `gnco_1m.adapters` (zero external package imports; see [**docs/INTEGRATION.md**](docs/INTEGRATION.md)):

- **Optimization Layer — `gnco-1m` (this repo):** $O(d)$-memory global non-convex optimizer, batched 2D spectral preconditioner, `INT8` state quantization, and `DDP`/`FSDP2` distributed Gram `Remez-3`.
- **Structural / Continual Memory Layer — [`causal-sheaf`](https://github.com/grizlizora/causal-sheaf):** Integrates via `gnco_param_groups(..., lr_scale, freeze_phase2)`, `HasGncoParamPolicy`, 0-d tensor `regime_gate.active` gating, and `verify_immutable_anchors`.
- **Mechanistic Safety & Intervention Layer — [`aegis-mi`](https://github.com/grizlizora/aegis-mi):** Integrates via `register_nullspace_post_hook`, atomic `pre_step_hook` veto, `post_step_hook` / `telemetry_sink` (`StepTelemetry`), zero-sync `opt.last_tau_mat`, and `opt.reset_state()`.

---

## 1-Command Verification (`< 30 s`, No Docker) & Quickstart

```bash
# Bootstrap local uv env + build native Rust PyO3 wheel + C ABI, then verify in ~23 s:
./start.sh && ./start.sh verify
```

`./start.sh verify` runs `9/9` Rust core invariants, 8 SymPy symbolic proofs + 50-case random $O(8)$/scale fuzzing + 5-regime GS-4 ablation, and 36 official external CPU benchmarks (`COCO/BBOB`, `UCI`, `MGH-1981`) written to [`benchmarks/results/external_cpu_verified.json`](benchmarks/results/external_cpu_verified.json). See [**VERIFY.md**](VERIFY.md) for GPU/Triton parity (`gnco-1m verify-hw`), `ruff`, `mypy`, and line-budget checks.

```python
from gnco_1m.adapters import GNCO1MTorchOptimizer

# Batched FP32/BF16 stochastic Transformer training (2x less state VRAM than AdamW)
opt = GNCO1MTorchOptimizer(model.parameters(), lr=2e-2, weight_decay=0.01, stochastic=True)

# Or blockwise INT8 m + sqrt(v)-UINT8 v (7.8x less state VRAM than AdamW)
opt_int8 = GNCO1MTorchOptimizer(model.parameters(), lr=2e-2, weight_decay=0.01, stochastic=True, state_quant="int8")
```

---

## Verified Highlights (Zero-Shot, `zero_posthoc_offset = true`)

All numbers below are copied verbatim from committed JSON reports in [`benchmarks/results/`](benchmarks/results/). Full per-function tables and methodology are in [**docs/BENCHMARKS.md**](docs/BENCHMARKS.md).

| Benchmark Suite | Hardware / Scope | Verified GNCO-1M Result | Baseline Comparison |
| :--- | :--- | :--- | :--- |
| **Moré–Garbow–Hillstrom (1981)** | CPU, 10 ACM TOMS 566 classics (100 evals) | **9 / 10 `#1` wins** (6-digit match on Watson) | **90.0%** vs L-BFGS, **100%** vs AdamW & Schedule-Free |
| **UCI `digits` / `breast_cancer`** | CPU, 2-layer MLP, 5 stratified 80/20 seeds | **96.83% ± 0.96%** (`digits`), **97.72% ± 0.43%** (`bc`) | Beats AdamW (`95.78%`), SF (`95.67%`), Fair Muon (`94.06%`) on `digits`; lowest variance on `bc` |
| **COCO / BBOB** (`cocoex 2.8.4`) | CPU, 24 C functions, $d=10$, 5 inst, 120 evals | **9 / 24 `#1` wins** across 6 optimizers | **54.2%** vs L-BFGS (`m=10`; **58.3%** at equal `m=6`), **70.8%** vs AdamW, **83.3%** vs Fair Muon |
| **50M FP32 Triton Scaling** | Live **NVIDIA L4** (`87/87` non-CEC2013 PASS) | **14.85 ms/step**, **228.94 GB/s** (98.3% L4 bus) | `2.48×` fused AdamW (`6.00 ms`); `1M`: `0.1804 ms` (`1.43×`, `377.04 GB/s`); `FP32` parity `3.13e-7` |
| **3.30M Stochastic Mini-GPT** | Live **NVIDIA L4**, 131k tokens, 120 steps | **FP32:** `2.6359` val (`#1`) @ **14.92 ms** (`12.60 MB`)<br>**INT8:** `2.2854` train (`#1`), `2.6422` val (`3.22 MB`) | **1.71× faster** & better val than Fair BF16 Muon (`25.52 ms`, `2.7777`); **2× / 7.8× less VRAM** than AdamW (`25.16 MB`, `2.9547`) |
| **Internal Stress + CEC 2013 LSGO** | Apple Silicon, 16 problems ($d \le 1000$) | **15 / 16 `#1` wins**; 0 GS-4 regressions | `R4` deep barrier crossed (`+2.365 -> -0.906`); amortized overhead `<= 1.25×` |

---

## Honest Scope & Limitations

| Capability | Verification Tier | Evidence & Scope Boundary |
| :--- | :---: | :--- |
| Deterministic & full-batch non-convex optimization ($O(d)$ memory) | **Live Hardware Verified (Apple Silicon + Linux x86_64)** | `9/10` MGH-1981, `96.83%` UCI `digits`, `15/16` internal + CEC2013 LSGO, `9/24` BBOB `#1` (`17/24` vs AdamW) |
| CUDA Triton HBM roofline (50M), Split CUDA Graphs & `INT8` Triton SR | **Live Hardware Verified (NVIDIA L4)** | `228.94 GB/s` @ 50M FP32, `3.13e-7` FP32 / `1.07e-4` BF16 3-step parity, `cuda_graph_capture = true`, `87/87` non-CEC2013 PASS |
| Stochastic mini-batch Transformer (Batched FP32 & `INT8`) | **Live Hardware Verified (NVIDIA L4 + CPU)** | `3.30M` Mini-GPT (`131,072` tokens, 120 steps): `#1` val (`2.6359`), `#1` train (`2.2854`, `3.22 MB` = `7.8×` less VRAM than AdamW); AdamW remains faster per raw step (`7.63 ms` vs `14.92 ms`) |
| Formal algebraic invariants & cross-platform builds | **Static / Symbolic / Multi-OS CI Verified** | 8 SymPy theorems + 50-case random $O(8)$/`[1e-6, 1e6]` fuzzing + 4-platform GitHub Actions CI (`Linux x86_64/ARM64`, `macOS ARM64`, `Windows x86_64`) |
| `DDP` / `FSDP2` (`DTensor`) & Physical TPU v5e | **Live 2-Rank `gloo` Verified / Cluster Pending** | 2-rank `gloo` parity `< 1e-5` (poisoned `full_tensor()`), `~2×` memory sharding, `NaN` consensus, JAX `zero_host_callbacks = true`; multi-node `8×H100` NVLink throughput & physical TPU v5e timing pending cluster hardware |
| 1000D noisy 1-sample SPSA (`cec2013_F15`) | **Known Variance Floor** | Ranks `2/8` (`4%` behind `SGD+Momentum`), bounded by irreducible $\Theta(\sqrt{d})$ 1-sample Rademacher SPSA variance |

---

## Design Inspirations & Mathematical Lineage

- **Spectral Momentum & Polar Orthogonalization (Muon / Polar-Express):** Adapts matrix-aware orthogonalization to a degree-3 Remez polynomial batched via orientation-normalized `torch.bmm`, extended with Zero-Materialization Distributed Gram `Remez-3` ($X X^\top = \sum_k X_k X_k^\top$) for sharded `DTensor`s.
- **Compact Secant / Gram Curvature (Byrd–Nocedal–Schnabel / L-BFGS):** Replaces dense $O(d^2)$ Hessians with a rank-$m$ ($m \le 6$) signed-secant Gram representation verified symbolically against 2-loop L-BFGS while remaining robust to indefinite negative curvature.
- **Non-Monotone Energy & Barrier Lifting (Zhang–Hager / SAM-style Escape / Cubic Hermite):** Combines a relativistic Zhang–Hager kinetic-energy ledger with 0-eval cubic Hermite estimation and non-local barrier-crossing probes to escape strict saddles and deep multi-basin traps.
- **Numerical Stability & Quantized State Precision (Blue-Scaling / `sqrt(v)`-Domain Stochastic Rounding):** Uses overflow-safe Blue norm scaling, FP32 master states under `bf16`, and blockwise `INT8`/`sqrt(v)`-`UINT8` with stateless Philox stochastic rounding to preserve 8-decade RMS dynamic range at `4×` lower state footprint.

---

## References & Primary Literature

- Byrd, R. H., Nocedal, J., & Schnabel, R. B. (1994). *Representations of quasi-Newton matrices and their use in limited memory methods*. Mathematical Programming, 63(1–3), 129–156.
- Zhang, H., & Hager, W. W. (2004). *A nonmonotone line search technique and its application to unconstrained optimization*. SIAM Journal on Optimization, 14(4), 1043–1056.
- Moré, J. J., Garbow, B. S., & Hillstrom, K. E. (1981). *Testing Unconstrained Optimization Software*. ACM TOMS, 7(1), 17–41.
- Hansen, N., Auger, A., Ros, R., Mersmann, O., Tušar, T., & Brockhoff, D. (2021). *COCO: A platform for comparing continuous optimizers in a black-box setting*. OMS, 36(1), 114–144.
- Defazio, A., Mishchenko, K., et al. (2024). *The Road Less Scheduled (Schedule-Free Optimization)*. NeurIPS 2024.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024). *Muon: An optimizer for hidden layers in neural networks*.

## License & Citation

MIT — see [LICENSE](LICENSE). Academic metadata: [**CITATION.cff**](CITATION.cff) | [**codemeta.json**](codemeta.json) | [**.zenodo.json**](.zenodo.json).
