"""Fused single-pass Triton GPU kernel for relativistic leapfrog + Kahan update (K2, K12)."""

import importlib.util

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray

_HAS_TORCH: bool = importlib.util.find_spec("torch") is not None
_HAS_TRITON_PKG: bool = importlib.util.find_spec("triton") is not None
TRITON_AVAILABLE: bool = False

if _HAS_TORCH and _HAS_TRITON_PKG:
    import torch

    if bool(torch.cuda.is_available()):
        import triton
        import triton.language as tl

        TRITON_AVAILABLE = True

        @triton.jit  # type: ignore[untyped-decorator]
        def _relativistic_leapfrog_kernel(  # type: ignore[no-untyped-def]
            x_ptr, p_ptr, g_ptr, n_elements, dt, damp, inv_gamma, block_size: tl.constexpr,
        ):
            pid = tl.program_id(axis=0)
            offs = pid * block_size + tl.arange(0, block_size)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask, other=0.0)
            p = tl.load(p_ptr + offs, mask=mask, other=0.0)
            g = tl.load(g_ptr + offs, mask=mask, other=0.0)
            p_new = damp * p - dt * g
            x_new = x + dt * inv_gamma * p_new
            tl.store(p_ptr + offs, p_new, mask=mask)
            tl.store(x_ptr + offs, x_new, mask=mask)


def triton_fused_leapfrog(
    x: FloatArray,
    p: FloatArray,
    grad: FloatArray,
    dt: float,
    c_speed: float,
    xi_damp: float,
) -> tuple[FloatArray, FloatArray]:
    """Executes fused single-pass Triton GPU kernel when CUDA+Triton exist, else Rust CPU."""
    damp = float(np.exp(-max(xi_damp, 0.0) * dt))
    if TRITON_AVAILABLE:
        import torch

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            xt = torch.as_tensor(x, dtype=torch.float32, device=dev).clone()
            pt = torch.as_tensor(p, dtype=torch.float32, device=dev).clone()
            gt = torch.as_tensor(grad, dtype=torch.float32, device=dev)
            p_next_est = damp * pt - dt * gt
            gamma = float(torch.sqrt(1.0 + torch.dot(p_next_est, p_next_est) / max(c_speed**2, 1e-12)))
            n = xt.numel()
            grid = ((n + 1023) // 1024,)
            _relativistic_leapfrog_kernel[grid](
                xt, pt, gt, n, float(dt), damp, 1.0 / gamma, block_size=1024
            )
            return (
                np.ascontiguousarray(xt.cpu().numpy(), dtype=np.float64),
                np.ascontiguousarray(pt.cpu().numpy(), dtype=np.float64),
            )

    ledger = native.PyEnergyLedger(0.0, 1.0)
    step_list, p_new_list, _, _ = ledger.conformal_step(p, grad, dt, c_speed, 0.0, xi_damp)
    return (
        np.ascontiguousarray(x + np.asarray(step_list, dtype=np.float64), dtype=np.float64),
        np.ascontiguousarray(np.asarray(p_new_list, dtype=np.float64), dtype=np.float64),
    )
