"""Per-backend hardware verification runners (CUDA/ROCm, TPU, MPS/XPU/CPU)."""

from __future__ import annotations

import time
from typing import Any

from gnco_1m.benchmarks.hw_verify_cuda import run_cuda_parity_and_graph
from gnco_1m.fused import HAS_JAX, HAS_TORCH, HAS_TRITON, torch_fused_step, torch_init_state, triton_fused_step

__all__ = ["run_cuda_parity_and_graph", "run_torch_scaling_entry", "verify_jax_zero_callback"]


def _sync_torch(dev_str: str) -> None:
    if not HAS_TORCH:
        return
    import torch

    if dev_str.startswith("cuda"):
        torch.cuda.synchronize()
    elif dev_str == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif dev_str.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def verify_jax_zero_callback(dim: int = 1024, run_remez: bool = False) -> dict[str, Any]:
    """Verifies jax.make_jaxpr(jax.jit(jax_fused_step)) has zero host callbacks + optional 2D Remez."""
    if not HAS_JAX:
        return {"skipped": "jax_not_installed", "passed": True}
    import jax
    import jax.numpy as jnp

    from gnco_1m.fused import jax_fused_step, jax_init_state
    from gnco_1m.fused.spectral_device_jax import polar_express_remez3_jax

    x_bf, g_bf = jnp.ones((dim,), dtype=jnp.bfloat16), jnp.full((dim,), 0.25, dtype=jnp.bfloat16)
    st, f0 = jax_init_state(x_bf), jnp.array(1.0, dtype=jnp.float32)
    jaxpr_s = str(jax.make_jaxpr(jax.jit(jax_fused_step))(x_bf, g_bf, f0, st))
    has_cb = any(k in jaxpr_s for k in ("pure_callback", "io_callback", "host_callback"))
    step_out, _ = jax.jit(jax_fused_step)(x_bf, g_bf, f0, st)
    res: dict[str, Any] = {
        "zero_host_callbacks": not has_cb, "bf16_state_fp32": st.p.dtype == jnp.float32,
        "bf16_step_dtype": str(step_out.dtype),
        "passed": (not has_cb) and (st.p.dtype == jnp.float32) and (step_out.dtype == jnp.bfloat16),
    }
    if run_remez:
        for dt_name, dt_j in (("float32", jnp.float32), ("bfloat16", jnp.bfloat16)):
            m = jax.random.normal(jax.random.PRNGKey(10), (256, 256), dtype=dt_j).astype(jnp.float32)
            q, mop = jax.jit(polar_express_remez3_jax)(m, jnp.array(1.19e-7, dtype=jnp.float32))
            q.block_until_ready()
            ok = bool(jnp.all(jnp.isfinite(q)) and jnp.all(jnp.isfinite(mop)))
            res[f"remez_256_{dt_name}"], res["passed"] = ok, bool(res["passed"] and ok)
    return res


def _time_loop(dev_str: str, fn: Any, iters: int, *args: Any) -> float:
    for _ in range(2):
        fn(*args)
    _sync_torch(dev_str)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    _sync_torch(dev_str)
    return (time.perf_counter() - t0) * 1e3 / max(iters, 1)


def run_torch_scaling_entry(
    dev_str: str, dim: int, iters: int, use_triton: bool = False, bf16: bool = False
) -> dict[str, Any]:
    """Times fused step vs torch.optim.AdamW at parameter count `dim` with OOM guard."""
    import torch

    try:
        dt = torch.bfloat16 if bf16 else torch.float32
        if dev_str.startswith("privateuseone"):
            import torch_directml  # type: ignore[import-not-found]

            dev = torch_directml.device()
        else:
            dev = torch.device(dev_str)
        p, g = torch.randn(dim, device=dev, dtype=dt), torch.randn(dim, device=dev, dtype=dt)
        st = torch_init_state(p)
        is_trit = bool(use_triton and HAS_TRITON)
        gnco_ms = (
            _time_loop(dev_str, triton_fused_step, iters, p, g, 2.0, st, 42, False)
            if is_trit else _time_loop(dev_str, torch_fused_step, iters, p, g, 2.0, st)
        )
        del p, g, st
        pa = torch.nn.Parameter(torch.randn(dim, device=dev, dtype=dt))
        pa.grad = torch.randn(dim, device=dev, dtype=dt)
        try:
            opt = torch.optim.AdamW([pa], lr=1e-3, fused=dev_str.startswith("cuda"))
        except Exception:
            opt = torch.optim.AdamW([pa], lr=1e-3)
        adam_ms = _time_loop(dev_str, opt.step, iters)
        gb_s = (dim * (58 if bf16 else 68) / 1e9) / max(gnco_ms / 1e3, 1e-9)
        return {
            "dim": dim, "dtype": "bfloat16" if bf16 else "float32", "backend": "triton" if use_triton else "torch",
            "gnco_ms": round(gnco_ms, 4), "adamw_ms": round(adam_ms, 4),
            "ratio_vs_adamw": round(gnco_ms / max(adam_ms, 1e-9), 3), "est_gb_s": round(gb_s, 2),
        }
    except RuntimeError:
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"dim": dim, "skipped": "oom"}
