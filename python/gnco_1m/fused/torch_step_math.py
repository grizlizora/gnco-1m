"""On-device PyTorch state, MPS-safe nilpotent BNS M_t, and stateless Philox BF16 SR."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

from gnco_1m.fused.torch_state import FusedTorchState

HAS_TORCH = importlib.util.find_spec("torch") is not None
torch: Any = None
if HAS_TORCH:
    import torch as _torch

    torch = _torch

__all__ = [
    "HAS_TORCH", "FusedTorchState", "compact_m_torch",
    "philox_bf16_sr_add", "rel_scale_f", "torch", "torch_init_state",
]


def philox_bf16_sr_add(x_bf16: Any, step_fp32: Any, step_id: int, seed: int = 42) -> tuple[Any, Any]:
    """Stateless Philox-style BF16 stochastic rounding on-device; returns (x_new_bf16, s_actual_fp32)."""
    assert torch is not None, "PyTorch is not installed"
    x_f32 = x_bf16.to(torch.float32)
    target = x_f32 + step_fp32.to(torch.float32)
    idx = torch.arange(target.numel(), device=target.device, dtype=torch.int64)
    k0 = (seed * 0x9E3779B9 + step_id * 0xBB67AE85) & 0xFFFFFFFF
    h = ((idx ^ k0) * 0xD2511F53) & 0xFFFFFFFF
    h = (((h >> 16) ^ h) * 0xCD9E8D57) & 0xFFFFFFFF
    rand16 = ((h >> 16) & 0xFFFF).to(torch.int32).reshape(target.shape)
    bits = target.contiguous().view(torch.int32)
    x_new_bf16 = ((bits + rand16) & (~0xFFFF)).view(torch.float32).to(torch.bfloat16)
    return x_new_bf16, x_new_bf16.to(torch.float32) - x_f32


def _device_supports_fp64(dev: Any) -> bool:
    """Returns False on MPS, DirectML (privateuseone), and Intel XPU without FP64 support."""
    if dev.type in ("mps", "privateuseone"):
        return False
    if dev.type == "xpu" and torch is not None:
        xpu = getattr(torch, "xpu", None)
        try:
            cap = xpu.get_device_capability(dev.index or 0) if xpu is not None else None
            return bool(cap.get("has_fp64", False)) if isinstance(cap, dict) else False
        except Exception:
            return False
    return True


def torch_init_state(x0: Any, max_rank: int = 6) -> FusedTorchState:
    """Allocates all optimizer buffers directly on x0.device (FP32 where FP64 unsupported)."""
    assert torch is not None, "PyTorch is not installed"
    if not (1 <= max_rank <= 8):
        raise ValueError("max_rank must be in [1, 8] for exact degree-8 nilpotent inverse")
    dev, d = x0.device, x0.numel()
    work_dt = torch.float64 if (x0.dtype == torch.float64 and _device_supports_fp64(dev)) else torch.float32
    x_flat = x0.detach().reshape(-1).to(work_dt)
    z, zm = torch.zeros(d, device=dev, dtype=work_dt), torch.zeros((max_rank, max_rank), device=dev, dtype=work_dt)
    return FusedTorchState(
        p=z.clone(), x_sf_avg=x_flat.clone(), g_prev=z.clone(), s_prev=z.clone(),
        s_prev2=z.clone(), n_prev=z.clone(), net_disp=z.clone(),
        s_buf=torch.zeros((max_rank, d), device=dev, dtype=work_dt),
        y_buf=torch.zeros((max_rank, d), device=dev, dtype=work_dt),
        g_ss=zm.clone(), g_sy=zm.clone(), g_yy=zm.clone(),
        valid_mask=torch.zeros(max_rank, device=dev, dtype=work_dt), max_rank=max_rank,
    )


def compact_m_torch(st: FusedTorchState, u: float) -> tuple[Any, Any, list[int]]:
    """Exact 2r x 2r Byrd-Nocedal-Schnabel M_t & G_U via nilpotent Euler product (MPS/CUDA/CPU)."""
    assert torch is not None
    r = st.count
    if r == 0:
        z = torch.zeros((0, 0), device=st.g_sy.device, dtype=st.g_sy.dtype)
        return z, z, []
    ring = list(range(r)) if r < st.max_rank else [(st.head + k) % st.max_rank for k in range(st.max_rank)]
    order = list(st.order) if st.order else ring
    idx = torch.tensor(order, device=st.g_sy.device, dtype=torch.long)
    ss_o = st.g_ss.index_select(0, idx).index_select(1, idx)
    sy_o = st.g_sy.index_select(0, idx).index_select(1, idx)
    yy_o = st.g_yy.index_select(0, idx).index_select(1, idx)
    r_mat = torch.triu(sy_o)
    d_diag = torch.clamp(torch.diagonal(r_mat), min=u)
    inv_sd = torch.rsqrt(d_diag)
    r_hat = (inv_sd.unsqueeze(1) * r_mat) * inv_sd.unsqueeze(0)
    eye, n_nil = torch.eye(r, device=sy_o.device, dtype=sy_o.dtype), torch.triu(r_hat, diagonal=1)
    n2 = n_nil @ n_nil
    r_inv = (inv_sd.unsqueeze(1) * ((eye - n_nil) @ (eye + n2) @ (eye + (n2 @ n2)))) * inv_sd.unsqueeze(0)
    w1 = r_inv.T @ (torch.diag(d_diag) + st.gamma_0 * yy_o) @ r_inv
    z0 = torch.zeros((r, r), device=sy_o.device, dtype=sy_o.dtype)
    m_mat = torch.cat([torch.cat([w1, -st.gamma_0 * r_inv.T], 1), torch.cat([-st.gamma_0 * r_inv, z0], 1)], 0)
    return m_mat, torch.cat([torch.cat([ss_o, sy_o], 1), torch.cat([sy_o.T, yy_o], 1)], 0), order


def rel_scale_f(k_t: float, q: float, v: float, c: float, u: float) -> float:
    """Exact algebraic relativistic scaling factor beta."""
    if k_t <= 0.0 or q <= u:
        return 0.0
    r = k_t / q
    rad = 2.0 * r + r * r * (max(v, 0.0) / max(c * c, u * u))
    return math.sqrt(rad) if rad > 0.0 else 0.0
