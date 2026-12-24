# Frequently Asked Questions (FAQ)

## 1. What problem does GNCO-1M solve?

GNCO-1M is an $O(d)$-memory global non-convex optimizer designed for high-dimensional optimization ($d \sim 10^6\text{–}10^9$) where standard first-order methods stall in ill-conditioned valleys or local basins and full second-order methods exceed $O(d^2)$ memory limits. It unifies a compact signed-secant curvature metric, a relativistic Zhang–Hager energy ledger, batched degree-3 Remez 2D spectral preconditioning, and non-local barrier tunneling in a Rust core with PyTorch, Triton, JAX/Optax, and C ABI frontends.

## 2. How can I verify the claims locally in under 30 seconds?

Clone the repository and run a single command on any standard laptop CPU (no Docker, no GPU required):

```bash
./start.sh && ./start.sh verify
```

In ~23 seconds, `./start.sh verify` runs 9 Rust core invariant tests, 8 SymPy symbolic algebraic proofs, 50-case random $O(d)$ rotation/scale fuzzing, the 5-regime GS-4 ablation suite, and 36 official external benchmarks (`COCO/BBOB` 24 functions, `UCI digits` & `breast_cancer` 5-fold CV MLPs, and `Moré–Garbow–Hillstrom 1981` 10 classics), writing raw JSON results to [`benchmarks/results/external_cpu_verified.json`](../benchmarks/results/external_cpu_verified.json). See [VERIFY.md](../VERIFY.md) for the full verification protocol and [BENCHMARKS.md](BENCHMARKS.md) for complete tables.

## 3. How does GNCO-1M compare to AdamW, Muon, and L-BFGS?

- **vs. AdamW:** On a live NVIDIA L4 `3.30M`-parameter stochastic causal Transformer (`131,072` tokens, 120 steps), GNCO-1M achieves `2.6359` validation loss vs. AdamW's `2.9547` while using `2×` less optimizer state VRAM (`12.60 MB` vs. `25.16 MB`), or `7.8×` less VRAM (`3.22 MB`) in `state_quant="int8"` mode (`2.6422` val loss). AdamW remains faster per raw step (`7.63 ms` vs. `14.92 ms`).
- **vs. Fair Zero-Sync BF16 Muon (`wd=0.01`):** On the same live L4 Mini-GPT benchmark, batched GNCO-1M beats Muon on train loss (`2.2963` vs. `2.4626`), validation loss (`2.6359` vs. `2.7777`), and wall-clock speed (`14.92 ms` vs. `25.52 ms`, `1.71×` faster). On COCO/BBOB, GNCO-1M wins `20/24` (`83.3%`) against Fair Muon.
- **vs. L-BFGS:** On Moré–Garbow–Hillstrom (1981), GNCO-1M wins `9/10` (`90%`) vs. `L-BFGS-B`; on COCO/BBOB, GNCO-1M wins `13/24` (`54.2%`) against default `L-BFGS-B (m=10)` and `14/24` (`58.3%`) at equal memory (`m=6`).

## 4. How do I use GNCO-1M as a drop-in PyTorch optimizer (FP32, INT8, or Distributed)?

```python
from gnco_1m.adapters import GNCO1MTorchOptimizer, GNCO1MDistributedOptimizer

# Batched FP32/BF16 stochastic Transformer training (torch.bmm + _foreach)
opt = GNCO1MTorchOptimizer(model.parameters(), lr=2e-2, weight_decay=0.01, stochastic=True)

# 74.4% less optimizer state VRAM (Blockwise INT8 m + sqrt(v)-UINT8 v + Philox SR)
opt_int8 = GNCO1MTorchOptimizer(model.parameters(), lr=2e-2, weight_decay=0.01, stochastic=True, state_quant="int8")

# Multi-GPU DDP / FSDP2 (DTensor) with Zero-Materialization Distributed Gram Remez-3
opt_dist = GNCO1MDistributedOptimizer(model.parameters(), lr=2e-2, weight_decay=0.01, stochastic=True)
```

For JAX/Optax, SciPy, DLPack, C ABI, and zero-dependency ecosystem interoperability (`causal-sheaf` & `aegis-mi` — `gnco_param_groups` with `lr_scale` and `freeze_phase2`, `verify_immutable_anchors`, `HasGncoParamPolicy`, `register_nullspace_post_hook`, atomic `pre_step_hook` / `post_step_hook` / `telemetry_sink`, zero-sync `opt.last_tau_mat`, and `opt.reset_state()`), see [INTEGRATION.md](INTEGRATION.md).

## 5. Why does `state_quant="int8"` quantize `v` in the `sqrt(v)` domain instead of linear INT8?

Second-moment estimates $v = \mathbb{E}[g^2]$ span 8+ orders of magnitude, causing linear 8-bit quantization to underflow small entries to zero and explode the RMS denominator $\sqrt{v} + \epsilon$. Storing $\sqrt{v}$ in blockwise `UINT8` (`B = 256`, `1.56%` FP32 scale overhead) with stateless Philox stochastic rounding halves the exponent span, adds a free unsigned bit (`65,025×` deterministic dynamic range in $v$-space), and directly quantizes the exact RMS denominator — cutting optimizer state VRAM by `74.4%` (`3.22 MB` vs. `25.16 MB` for AdamW on Mini-GPT) with only `+0.006` validation loss delta vs. FP32.

## 6. How does distributed training preserve 2D spectral preconditioning without `full_tensor()` OOM?

Standard FSDP/TP row- or column-sharding slices 2D weight matrices across ranks, which breaks local polar orthogonalization. For `DTensor` `Shard(0)` and `Shard(1)` matrices, GNCO-1M uses an exact Zero-Materialization Distributed Gram `Remez-3` identity ($X X^\top = \sum_k X_k X_k^\top$ for `Shard(1)`, $X^\top X = \sum_k X_k^\top X_k$ for `Shard(0)`) with a `NaN`-safe `ReduceOp.MAX` global norm — computing the exact full-matrix polar factor without ever materializing `full_tensor()`. For replicated `DDP`, LPT Owner-Rank sharding assigns intact 2D matrices across ranks to divide state memory and `Remez-3` compute by $W\times$.

## 7. What are the honest limitations right now?

- **Multi-node `8×H100` / `64×GPU` NVLink throughput** has not yet been measured on a physical multi-node cluster; distributed verification today proves 2-rank `gloo` numerical parity (`< 1e-5` with poisoned `full_tensor()`), `~2×` per-rank memory sharding, and deadlock-free `NaN` consensus.
- **Physical Google Cloud TPU v5e timing** is pending TPU quota (pure-XLA `jax.jit` with `zero_host_callbacks = true` and `jax.lax.scan` 2D `bf16`/`fp16` parity are verified on JAX GPU/CPU).
- **1000D noisy 1-sample SPSA (`cec2013_F15`)** ranks `2/8` (4% behind `SGD+Momentum`), bounded by 1-sample SPSA variance.
