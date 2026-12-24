"""Blockwise INT8 / sqrt(v)-UINT8 quantized stochastic optimizer step."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.spectral_device import tau_mat_torch
from gnco_1m.fused.spectral_device_jax import mat2d_shape
from gnco_1m.fused.state_quant import QuantizedTensor, dequantize_sym_int8
from gnco_1m.fused.stochastic_torch import (
    StochasticTorchState,
    polar_express_remez3_fast_torch,
    remez3_schedule_py,
    stochastic_torch_step,
)
from gnco_1m.fused.torch_step_math import torch
from gnco_1m.fused.triton_quant import triton_quant_nesterov_2d, triton_quant_rms_1d

__all__ = ["stochastic_quant_step"]


def _zero_quant(shape: tuple[int, ...], numel: int, device: Any, block_size: int, mode: str) -> QuantizedTensor:
    assert torch is not None
    n_b = max(1, (numel + block_size - 1) // block_size)
    q_dt = torch.int8 if mode == "sym_int8" else torch.uint8
    return QuantizedTensor(
        q=torch.zeros((n_b, block_size), device=device, dtype=q_dt),
        scale=torch.zeros((n_b,), device=device, dtype=torch.float32),
        shape=shape, numel=numel, block_size=block_size, mode=mode,
    )


def stochastic_quant_step(
    param: Any,
    grad: Any,
    p_state: dict[str, Any],
    lr: float = 2e-2,
    weight_decay: float = 0.0,
    seed: int = 42,
    block_size: int = 256,
    min_numel: int = 4096,
    numel_override: int | None = None,
) -> float:
    """Stochastic step storing m in blockwise INT8 & v in sqrt(v)-UINT8 (0 syncs on steps 2..31)."""
    assert torch is not None, "PyTorch is not installed"
    if param.numel() < min_numel:
        return stochastic_torch_step(
            param, grad, p_state, lr=lr, weight_decay=weight_decay, numel_override=numel_override,
        )
    dev = param.device
    shape, numel = tuple(param.shape), int(param.numel())
    if "stoch_state" not in p_state:
        p_state["stoch_state"] = StochasticTorchState(
            m=_zero_quant(shape, numel, dev, block_size, "sym_int8"),
        )
    st: StochasticTorchState = p_state["stoch_state"]
    st.step += 1
    u = float(torch.finfo(torch.float32).eps)
    g = grad.detach().to(torch.float32)
    dims = mat2d_shape(shape)

    with torch.no_grad():
        if dims is not None:
            r, c = dims
            if st.is_coupled_2d is None or (st.step % 32 == 0):
                m_f32 = dequantize_sym_int8(st.m, dtype=torch.float32)
                st.tau_m = tau_mat_torch((g + 0.95 * m_f32).reshape(r, c), u)
                st.is_coupled_2d = st.tau_m > 0.1
            if st.is_coupled_2d:
                if st.remez_coeffs is None:
                    can_bf16 = param.is_cuda and param.dtype != torch.float64 and torch.cuda.is_bf16_supported()
                    st.use_bf16 = bool(can_bf16)
                    st.remez_coeffs = remez3_schedule_py(
                        min(r, c), tau_noise=0.1, k_iters=4, u=u, safety=(1.01 if st.use_bf16 else 1.0),
                    )
                u_2d, st.m = triton_quant_nesterov_2d(g, st.m, st.step, seed)
                q_2d = polar_express_remez3_fast_torch(
                    u_2d.reshape(r, c), st.remez_coeffs, u=u, use_bf16=st.use_bf16,
                )
                if weight_decay > 0.0:
                    param.mul_(1.0 - lr * weight_decay)
                scale_2d = lr * math.sqrt(max(1.0, float(r) / float(c)))
                q_out = q_2d.reshape(shape)
                param.add_(q_out if q_out.dtype == param.dtype else q_out.to(param.dtype), alpha=-scale_2d)
                p_state["last_tau_mat"] = st.tau_m
                return st.tau_m

        if st.v is None:
            st.v = _zero_quant(shape, numel, dev, block_size, "sqrt_uint8")
        lr_1d = lr / (1.0 + math.log(max(numel_override or numel, 2)))
        st.m, st.v = triton_quant_rms_1d(param, g, st.m, st.v, st.step, lr_1d, weight_decay, seed)
        p_state["last_tau_mat"] = st.tau_m
        return st.tau_m
