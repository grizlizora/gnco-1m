"""Python wrappers for fused Triton INT8/sqrt(v)-UINT8 kernels + FTZ/deadband eager fallback."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.quant_guards import nan_fmax_amax
from gnco_1m.fused.state_quant import (
    _MAX_VAL,
    _MIN_NORM,
    QuantizedTensor,
    _pad_blocks,
    _philox_u24,
    dequantize_sqrt_uint8,
    dequantize_sym_int8,
)
from gnco_1m.fused.torch_step_math import torch
from gnco_1m.fused.triton_quant_kernels import HAS_TRITON, triton_q_nesterov_2d_kernel, triton_q_rms_1d_kernel

__all__ = [
    "HAS_TRITON", "triton_q_nesterov_2d_kernel", "triton_q_rms_1d_kernel",
    "triton_quant_nesterov_2d", "triton_quant_rms_1d",
]

_DEADBAND_FRAC = 0.01


def _quant_deadband(
    x: Any, prev_qt: QuantizedTensor, step_id: int, seed: int, salt: int, mode: str,
) -> QuantizedTensor:
    assert torch is not None
    bs = prev_qt.block_size
    if mode == "sym_int8":
        flat = torch.nan_to_num(x.detach().reshape(-1).to(torch.float32), nan=0.0, posinf=_MAX_VAL, neginf=-_MAX_VAL)
        blk, n_b = _pad_blocks(flat.clamp(-_MAX_VAL, _MAX_VAL), bs)
        s_new = nan_fmax_amax(blk.abs(), dim=1)
        qmax, lo_q, q_dt = 127.0, -127.0, torch.int8
    else:
        flat = torch.nan_to_num(x.detach().reshape(-1).to(torch.float32), nan=0.0, posinf=_MAX_VAL, neginf=0.0)
        blk, n_b = _pad_blocks(torch.sqrt(flat.clamp(0.0, _MAX_VAL)), bs)
        s_new = nan_fmax_amax(blk, dim=1)
        qmax, lo_q, q_dt = 255.0, 0.0, torch.uint8
    valid = s_new > _MIN_NORM
    s_old = prev_qt.scale
    keep = valid & (s_old > 0.0) & (s_new <= s_old) & ((s_old - s_new) <= _DEADBAND_FRAC * s_old)
    s_use = torch.where(keep, s_old, s_new)
    scale = torch.where(valid, s_use, torch.zeros_like(s_use))
    inv_s = torch.where(valid, qmax / torch.where(valid, s_use, torch.ones_like(s_use)), torch.zeros_like(s_use))
    u = _philox_u24(n_b * bs, flat.device, step_id, seed, salt).reshape(n_b, bs)
    q = torch.floor((blk * inv_s.unsqueeze(1)).clamp(lo_q, qmax) + u).clamp(lo_q, qmax).to(q_dt)
    prev_qt.q.copy_(q)
    prev_qt.scale.copy_(scale)
    return prev_qt


def _out_ok(out: Any | None, ref: Any, contig: bool = True) -> bool:
    return (
        out is not None and out.device == ref.device and out.dtype == ref.dtype
        and (out.is_contiguous() and out.numel() >= ref.numel() if contig else tuple(out.shape) == tuple(ref.shape))
    )


def triton_quant_nesterov_2d(
    g: Any, m_qt: QuantizedTensor, step_id: int, seed: int, out: Any | None = None,
) -> tuple[Any, QuantizedTensor]:
    """Fused Triton INT8 Nesterov update on CUDA with pooled `out` buffer & exact PyTorch fallback."""
    assert torch is not None
    if HAS_TRITON and g.is_cuda and m_qt.block_size == 256 and g.dtype == torch.float32:
        assert triton_q_nesterov_2d_kernel is not None
        g_flat = g.detach().contiguous().reshape(-1)
        use_out = _out_ok(out, g_flat, contig=True)
        u_flat = out.view(-1)[: g_flat.numel()] if (out is not None and use_out) else torch.empty_like(g_flat)
        c1_init = ((int(step_id) & 0xFFFFFFFF) * 0x7F4A7C15) & 0xFFFFFFFF
        triton_q_nesterov_2d_kernel[(int(m_qt.scale.numel()),)](
            g_flat, m_qt.q.reshape(-1), m_qt.scale, u_flat, g_flat.numel(), c1_init, int(seed) & 0xFFFFFFFF, BLOCK=256,
        )
        u_res = u_flat.reshape(g.shape)
        if out is not None and not use_out and _out_ok(out, g, contig=False):
            out.copy_(u_res)
            return out, m_qt
        return u_res, m_qt
    m = dequantize_sym_int8(m_qt, dtype=g.dtype).mul_(0.95).add_(g)
    m = torch.where(m.abs() < _MIN_NORM, torch.zeros_like(m), m)
    if out is not None and _out_ok(out, g, contig=True):
        u_out = out.view(-1)[: g.numel()].reshape(g.shape)
        torch.add(g, m, alpha=0.95, out=u_out)
    else:
        u_out = g.add(m, alpha=0.95)
        if out is not None and _out_ok(out, g, contig=False):
            out.copy_(u_out)
            u_out = out
    return u_out, _quant_deadband(m, m_qt, step_id, seed, salt=0, mode="sym_int8")


def triton_quant_rms_1d(
    param: Any, g: Any, m_qt: QuantizedTensor, v_qt: QuantizedTensor,
    step_id: int, lr_1d: float, weight_decay: float, seed: int,
) -> tuple[QuantizedTensor, QuantizedTensor]:
    """Fused Triton INT8+sqrt(v)-UINT8 1D RMS update on CUDA with FTZ/deadband PyTorch fallback."""
    assert torch is not None
    bc1, sqrt_bc2 = 1.0 - 0.9**step_id, math.sqrt(1.0 - 0.99**step_id)
    wd_scale = (1.0 - lr_1d * weight_decay) if weight_decay > 0.0 else 1.0
    can_tri = (
        HAS_TRITON and param.is_cuda and param.is_contiguous()
        and param.dtype == torch.float32 and m_qt.block_size == 256
    )
    if can_tri:
        assert triton_q_rms_1d_kernel is not None
        g_flat = g.detach().contiguous().reshape(-1)
        c1m = ((int(step_id) & 0xFFFFFFFF) * 0x7F4A7C15) & 0xFFFFFFFF
        c1v = (c1m + 0x5BD1E995) & 0xFFFFFFFF
        triton_q_rms_1d_kernel[(int(m_qt.scale.numel()),)](
            param.detach().reshape(-1), g_flat, m_qt.q.reshape(-1), m_qt.scale,
            v_qt.q.reshape(-1), v_qt.scale, g_flat.numel(), c1m, c1v, int(seed) & 0xFFFFFFFF,
            lr_1d, wd_scale, bc1, sqrt_bc2, BLOCK=256,
        )
        return m_qt, v_qt
    m = dequantize_sym_int8(m_qt, dtype=g.dtype).mul_(0.9).add_(g, alpha=0.1)
    m = torch.where(m.abs() < _MIN_NORM, torch.zeros_like(m), m)
    v = dequantize_sqrt_uint8(v_qt, dtype=g.dtype).mul_(0.99).addcmul_(g, g, value=0.01)
    v = torch.where(v.abs() < _MIN_NORM, torch.zeros_like(v), v)
    if weight_decay > 0.0:
        param.mul_(wd_scale)
    upd = (m * (sqrt_bc2 / bc1)) / (v.clamp_min(0.0).sqrt() + 1e-8 * sqrt_bc2)
    param.add_(upd.to(param.dtype), alpha=-lr_1d)
    return (
        _quant_deadband(m, m_qt, step_id, seed, salt=0, mode="sym_int8"),
        _quant_deadband(v, v_qt, step_id, seed, salt=1, mode="sqrt_uint8"),
    )
