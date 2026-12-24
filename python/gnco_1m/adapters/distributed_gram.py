""".1: Zero-full_tensor() distributed Gram Remez-3 & tau_mat (FP32 + INT8)."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.adapters.distributed_gram_ops import (
    _dist_max_abs_and_scale,
    extract_1d_shard_spec,
    polar_express_remez3_dist_torch,
    tau_mat_dist_torch,
)
from gnco_1m.fused.state_quant import (
    QuantizedTensor,
    dequantize_sqrt_uint8,
    dequantize_sym_int8,
    quantize_sqrt_uint8,
    quantize_sym_int8,
)
from gnco_1m.fused.stochastic_torch import StochasticTorchState, remez3_schedule_py
from gnco_1m.fused.torch_step_math import _device_supports_fp64, torch

__all__ = [
    "_dist_max_abs_and_scale",
    "extract_1d_shard_spec",
    "polar_express_remez3_dist_torch",
    "stochastic_dist_gram_step",
    "tau_mat_dist_torch",
]


def stochastic_dist_gram_step(
    param: Any, grad: Any, p_state: dict[str, Any], shard_dim: int, pg: Any,
    global_shape: tuple[int, int], lr: float = 2e-2, weight_decay: float = 0.0,
    state_quant: str = "fp32", seed: int = 42, strict_finite: bool = True,
) -> float:
    """Updates local DTensor shard directly via distributed Gram (FP32 or INT8, NaN-safe)."""
    assert torch is not None
    import torch.distributed as dist

    _ = strict_finite
    p_loc, g_loc = getattr(param, "_local_tensor", param), getattr(grad, "_local_tensor", grad)
    r_g, c_g, dev = global_shape[0], global_shape[1], p_loc.device
    use_q = state_quant == "int8"
    w_dt = torch.float32 if use_q else (
        torch.float64 if (p_loc.dtype == torch.float64 and _device_supports_fp64(dev)) else torch.float32
    )
    if "stoch_state" not in p_state:
        z0 = torch.zeros(p_loc.shape, device=dev, dtype=w_dt)
        m_init: Any = quantize_sym_int8(z0, 0, seed, salt=0) if use_q else z0
        p_state["stoch_state"] = StochasticTorchState(m=m_init)
    st: StochasticTorchState = p_state["stoch_state"]
    g = g_loc.detach().to(w_dt)
    g_fin = 1 if (g.numel() == 0 or bool(torch.isfinite(g).all())) else 0
    flag = torch.tensor(g_fin, dtype=torch.int32, device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=pg)
    if int(flag.item()) == 0:
        p_state["last_tau_mat"] = st.tau_m
        return st.tau_m

    st.step += 1
    u = float(torch.finfo(w_dt).eps)
    m_f = dequantize_sym_int8(st.m, dtype=w_dt) if isinstance(st.m, QuantizedTensor) else st.m
    with torch.no_grad():
        if st.is_coupled_2d is None or (st.step % 32 == 0):
            st.tau_m = tau_mat_dist_torch(g + 0.95 * m_f, global_shape, shard_dim, pg, u)
            st.is_coupled_2d = st.tau_m > 0.1
        if st.is_coupled_2d:
            if st.remez_coeffs is None:
                st.use_bf16 = bool(p_loc.is_cuda and p_loc.dtype != torch.float64 and torch.cuda.is_bf16_supported())
                st.remez_coeffs = remez3_schedule_py(min(r_g, c_g), 0.1, 4, u, 1.01 if st.use_bf16 else 1.0)
            m_f.mul_(0.95).add_(g)
            q_loc = polar_express_remez3_dist_torch(
                g.add(m_f, alpha=0.95), shard_dim, pg, st.remez_coeffs, u, st.use_bf16,
            )
            if use_q:
                st.m = quantize_sym_int8(m_f, st.step, seed, salt=0)
            if weight_decay > 0.0:
                p_loc.mul_(1.0 - lr * weight_decay)
            sc = lr * math.sqrt(max(1.0, float(r_g) / float(c_g)))
            p_loc.add_(q_loc if q_loc.dtype == p_loc.dtype else q_loc.to(p_loc.dtype), alpha=-sc)
        else:
            if st.v is None:
                v_f = torch.zeros_like(m_f)
            elif isinstance(st.v, QuantizedTensor):
                v_f = dequantize_sqrt_uint8(st.v, dtype=w_dt)
            else:
                v_f = st.v
            m_f.mul_(0.9).add_(g, alpha=0.1)
            v_f.mul_(0.99).addcmul_(g, g, value=0.01)
            if use_q:
                st.m = quantize_sym_int8(m_f, st.step, seed, salt=0)
                st.v = quantize_sqrt_uint8(v_f, st.step, seed, salt=1)
            else:
                st.v = v_f
            lr_1d = lr / (1.0 + math.log(max(r_g * c_g, 2)))
            if weight_decay > 0.0:
                p_loc.mul_(1.0 - lr_1d * weight_decay)
            upd = (m_f / (1.0 - 0.9**st.step)) / ((v_f / (1.0 - 0.99**st.step)).sqrt() + 1e-8)
            p_loc.add_(upd.to(p_loc.dtype), alpha=-lr_1d)
        p_state["last_tau_mat"] = st.tau_m
        return st.tau_m
