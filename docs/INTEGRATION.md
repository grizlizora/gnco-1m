# Integration Guide

`gnco-1m` provides drop-in adapters for PyTorch, multi-GPU `DDP`/`FSDP2`, JAX/Optax, SciPy, zero-copy DLPack, C ABI, and zero-hard-dependency ecosystem interoperability with `causal-sheaf` and `aegis-mi`.

All public Python adapters are exported from `gnco_1m.adapters`.

---

## 1. PyTorch (`GNCO1MTorchOptimizer` & `state_quant="int8"`)

In stochastic mode (`stochastic=True`), `GNCO1MTorchOptimizer` automatically routes 2D weight matrices through orientation-normalized batched `torch.bmm`/`baddbmm` degree-3 Remez Polar-Express orthogonalization and 1D parameters through `_foreach` RMS updates (0 host syncs on 31/32 steps).

```python
from gnco_1m.adapters import GNCO1MTorchOptimizer

# Batched FP32/BF16 stochastic Transformer training (2x less state VRAM than AdamW)
opt = GNCO1MTorchOptimizer(
    model.parameters(),
    lr=2e-2,
    weight_decay=0.01,
    stochastic=True,
)

# Blockwise INT8 m + sqrt(v)-UINT8 v with Philox stochastic rounding (-74.4% state VRAM vs FP32)
opt_int8 = GNCO1MTorchOptimizer(
    model.parameters(),
    lr=2e-2,
    weight_decay=0.01,
    stochastic=True,
    state_quant="int8",
)
```

For full-batch / deterministic non-convex optimization (`stochastic=False`), pass a standard PyTorch closure returning the scalar loss:

```python
opt_det = GNCO1MTorchOptimizer(model.parameters(), lr=1.0, stochastic=False)
loss = opt_det.step(closure)
```

---

## 2. Multi-GPU `DDP` & `FSDP2` (`GNCO1MDistributedOptimizer`)

`GNCO1MDistributedOptimizer` preserves exact 2D spectral preconditioning across distributed ranks:

- **Replicated `DDP`:** LPT Owner-Rank ZeRO-1 sharding assigns intact 2D matrices across ranks with pipelined async `dist.broadcast` and 4-byte `all_grads_finite_consensus` deadlock-free `NaN` protection.
- **Sharded `FSDP2` / Tensor-Parallel (`DTensor`):** Uses Zero-Materialization Distributed Gram `Remez-3` ($X X^\top = \sum_k X_k X_k^\top$ for `Shard(1)`, $X^\top X = \sum_k X_k^\top X_k$ for `Shard(0)`) with a `NaN`-safe `ReduceOp.MAX` global norm, avoiding `DTensor.full_tensor()` OOM.

```python
from gnco_1m.adapters import GNCO1MDistributedOptimizer

opt_dist = GNCO1MDistributedOptimizer(
    model.parameters(),
    lr=2e-2,
    weight_decay=0.01,
    stochastic=True,
    state_quant="fp32",  # or "int8"
)
```

---

## 3. JAX / Optax (`gnco1m_optax`)

Pure-XLA `jax.jit`-compatible Optax `GradientTransformation` with `zero_host_callbacks = true`, `jax.lax.scan` 2D spectral preconditioning, and automatic FP32 master-state promotion for `bfloat16` parameters:

```python
import jax
from gnco_1m.adapters import gnco1m_optax

tx = gnco1m_optax(lr=2e-2, weight_decay=0.01)
opt_state = tx.init(params)

@jax.jit
def update_step(params, grads, opt_state):
    updates, opt_state = tx.update(grads, opt_state, params)
    params = jax.tree.map(lambda p, u: p + u, params, updates)
    return params, opt_state
```

---

## 4. SciPy `minimize`, DLPack & C ABI

### SciPy Drop-In (`gnco1m_minimize`)

```python
import numpy as np
from gnco_1m.adapters import gnco1m_minimize

res = gnco1m_minimize(fun_and_grad, x0=np.zeros(1000), max_evals=120)
print(res.fun, res.x.shape)
```

### Zero-Copy DLPack (`from_dlpack_1d`, `to_dlpack_1d`)

Exchange contiguous 1D parameter/gradient buffers with NumPy, PyTorch, JAX, or CuPy without host copies via `from_dlpack_1d` and `to_dlpack_1d`.

### Native C ABI (`libgnco`)

Build the C-callable static/shared library with `cargo build --release -p gnco-cabi` and include [`crates/gnco-cabi/include/gnco.h`](../crates/gnco-cabi/include/gnco.h).

---

## 5. Ecosystem Interoperability (`causal-sheaf` & `aegis-mi`)

`gnco_1m.adapters` provides duck-typed, zero-hard-dependency interoperability hooks (no imports of `causal_wm` or `aegis_mi`, and `pyproject.toml` stays dependency-free):

### Parameter Groups, Anchor Locks & Phase-2 Freezing (`causal-sheaf`)

- `gnco_param_groups(target, lr=None, weight_decay=0.01, fast_lr_scale=1.0, respect_active_gate=True, freeze_phase2=False)`:
  - Separates 2D/1D weight-decay groups and stores `"lr_scale"` when `lr=None` so `GNCO1MTorchOptimizer(groups, lr=1e-3)` scales each group relative to the optimizer's `lr`.
  - Automatically excludes immutable anchor parameters (`base_weight`, `base_bias`) and honors any module or wrapper handle implementing `HasGncoParamPolicy`.
  - Reads `regime_gate.active` safely for both Python `bool` and 0-d `torch.Tensor` buffers.
  - When `freeze_phase2=True`, excludes dormant Phase-2 parameters (`fast_*`, `out_f*`, `scale`, `transition.scale`, `out_proj.bias`).
- `verify_immutable_anchors(target)` inspects all submodules exposing `verify_base_integrity()` and raises on any anchor drift.

```python
from gnco_1m.adapters import (
    GNCO1MTorchOptimizer,
    gnco_param_groups,
    verify_immutable_anchors,
)

groups = gnco_param_groups(
    model,
    lr=None,
    weight_decay=0.01,
    fast_lr_scale=2.0,
    freeze_phase2=True,
)
opt = GNCO1MTorchOptimizer(groups, lr=1e-3, stochastic=True)
verify_immutable_anchors(model)
```

### Nullspace Projection, Step Hooks, Telemetry & Rollback (`aegis-mi`)

- **Step hooks & telemetry:** `GNCO1MTorchOptimizer` and `GNCO1MDistributedOptimizer` accept optional `pre_step_hook` (returning `False` atomically vetoes the step, leaving parameters and optimizer state untouched), `post_step_hook`, and `telemetry_sink` emitting `StepTelemetry` — with zero overhead and zero allocations when unused.
- **Nullspace projection:** `register_nullspace_post_hook(optimizer, param, basis)` registers a post-step hook projecting updates onto the FP32 right nullspace of `basis`.
- **Zero-sync diagnostics & state rollback:**
  - `opt.last_tau_mat` returns the cached host-float max `tau_mat` across stepped parameters (`None` before the first step), avoiding device synchronization.
  - `opt.reset_state()` safely zeroes FP32 or `state_quant="int8"` (`QuantizedTensor.zero_()`) momentum/variance buffers, fused Gram/history tensors, and scalar energy ledgers on rollback.

```python
from gnco_1m.adapters import (
    GNCO1MTorchOptimizer,
    StepTelemetry,
    register_nullspace_post_hook,
)

def on_telemetry(t: StepTelemetry) -> None:
    ...  # inspect t.step, t.max_tau_mat, t.vetoed

opt = GNCO1MTorchOptimizer(
    model.parameters(),
    lr=2e-2,
    stochastic=True,
    state_quant="int8",
    telemetry_sink=on_telemetry,
)
register_nullspace_post_hook(opt, target_param, protected_basis)

# On causal intervention / rollback:
opt.reset_state()
```
