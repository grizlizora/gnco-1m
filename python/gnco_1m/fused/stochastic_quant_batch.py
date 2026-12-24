"""Batched INT8/sqrt(v)-UINT8 GPU Turbo step with persistent workspace pool & orientation bmm."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from gnco_1m.fused import stochastic_torch as _st
from gnco_1m.fused.spectral_device_jax import mat2d_shape
from gnco_1m.fused.state_quant import dequantize_sym_int8
from gnco_1m.fused.stochastic_quant import _zero_quant
from gnco_1m.fused.stochastic_torch_batch import polar_express_remez3_batch_torch, tau_mat_batch_torch
from gnco_1m.fused.torch_step_math import torch
from gnco_1m.fused.triton_quant import triton_quant_nesterov_2d, triton_quant_rms_1d

__all__ = ["_WORKSPACE_POOL", "clear_quant_workspace", "step_quant_stochastic_batch"]

_WORKSPACE_POOL: dict[tuple[int, str], Any] = {}


def clear_quant_workspace() -> None:
    _WORKSPACE_POOL.clear()


def _get_workspace(device: Any, name: str, numel: int, dtype: Any) -> Any:
    assert torch is not None
    key = (-1 if device.index is None else int(device.index), f"{device.type}:{name}")
    buf = _WORKSPACE_POOL.get(key)
    if buf is None or buf.device != device or buf.dtype != dtype or int(buf.numel()) < numel:
        buf = torch.empty((numel,), device=device, dtype=dtype)
        _WORKSPACE_POOL[key] = buf
    return buf[:numel]


def _refresh_quant_tau(refresh: list[tuple[Any, Any, _st.StochasticTorchState, tuple[int, int], Any]]) -> None:
    assert torch is not None
    buckets: dict[tuple[int, int, Any], list[tuple[Any, Any, Any, tuple[int, int]]]] = defaultdict(list)
    for p, g, st, dims, dev in refresh:
        buckets[(min(dims), max(dims), dev)].append((p, g, st, dims))
    by_dev: dict[Any, tuple[list[Any], list[_st.StochasticTorchState]]] = {}
    u = float(torch.finfo(torch.float32).eps)
    for (_sr, _sc, dev), items in buckets.items():
        mats = [((g + 0.95 * dequantize_sym_int8(st.m, dtype=torch.float32)).reshape(r, c).T if r > c
                 else (g + 0.95 * dequantize_sym_int8(st.m, dtype=torch.float32)).reshape(r, c))
                for _p, g, st, (r, c) in items]
        ts_list, st_list = by_dev.setdefault(dev, ([], []))
        ts_list.append(tau_mat_batch_torch(torch.stack(mats, dim=0), u).to(torch.float32))
        st_list.extend(it[2] for it in items)
    for ts_list, st_list in by_dev.values():
        for st, tv in zip(st_list, torch.cat(ts_list, dim=0).tolist(), strict=True):
            st.tau_m, st.is_coupled_2d = float(tv), float(tv) > 0.1


def step_quant_stochastic_batch(
    entries: list[tuple[Any, Any, dict[str, Any]]], lr: float = 2e-2, weight_decay: float = 0.0,
    seed: int = 42, block_size: int = 256, min_numel: int = 4096,
) -> None:
    """Batched INT8/sqrt(v)-UINT8 step: persistent pool + orientation-merged bmm + _foreach."""
    assert torch is not None, "PyTorch is not installed"
    if not entries:
        return
    u = float(torch.finfo(torch.float32).eps)
    active: list[tuple[Any, Any, _st.StochasticTorchState, dict[str, Any], tuple[int, int] | None]] = []
    refresh: list[tuple[Any, Any, _st.StochasticTorchState, tuple[int, int], Any]] = []
    with torch.no_grad():
        for p, grad, p_st in entries:
            if grad is None or not getattr(p, "requires_grad", True):
                continue
            numel = int(p.numel())
            if numel < min_numel:
                _st.stochastic_torch_step(p, grad, p_st, lr=lr, weight_decay=weight_decay)
                continue
            dev, shape = p.device, tuple(p.shape)
            if "stoch_state" not in p_st:
                p_st["stoch_state"] = _st.StochasticTorchState(m=_zero_quant(shape, numel, dev, block_size, "sym_int8"))
            st: _st.StochasticTorchState = p_st["stoch_state"]
            st.step += 1
            g = torch.nan_to_num(grad.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            dims = mat2d_shape(shape)
            active.append((p, g, st, p_st, dims))
            if dims is not None and (st.is_coupled_2d is None or (st.step % 32 == 0)):
                refresh.append((p, g, st, dims, dev))
        if refresh:
            _refresh_quant_tau(refresh)
        buckets: dict[
            tuple[int, int, bool, Any], list[tuple[Any, Any, _st.StochasticTorchState, dict[str, Any], tuple[int, int]]]
        ] = defaultdict(list)
        for p, g, st, p_st, dims in active:
            if dims is not None and st.is_coupled_2d:
                r, c = dims
                if st.remez_coeffs is None:
                    st.use_bf16 = bool(p.is_cuda and p.dtype != torch.float64 and torch.cuda.is_bf16_supported())
                    st.remez_coeffs = _st.remez3_schedule_py(
                        min(r, c), tau_noise=0.1, k_iters=4, u=u, safety=(1.01 if st.use_bf16 else 1.0),
                    )
                buckets[(min(r, c), max(r, c), st.use_bf16, p.device)].append((p, g, st, p_st, dims))
                continue
            if st.v is None:
                st.v = _zero_quant(tuple(p.shape), int(p.numel()), p.device, block_size, "sqrt_uint8")
            lr_1d = lr / (1.0 + math.log(max(int(p.numel()), 2)))
            st.m, st.v = triton_quant_rms_1d(p, g, st.m, st.v, st.step, lr_1d, weight_decay, seed)
            p_st["last_tau_mat"] = st.tau_m

        by_dev_dt: dict[tuple[Any, Any], tuple[list[Any], list[Any], list[float]]] = {}
        for (sr, sc, use_bf16, dev), b_items in buckets.items():
            b_sz = len(b_items)
            u_stack = _get_workspace(dev, f"u2d_{sr}x{sc}", b_sz * sr * sc, torch.float32).view(b_sz, sr, sc)
            u_tmp = _get_workspace(dev, "u_flat", sr * sc, torch.float32)
            for bi, (_p, g, st, _pst, (r, c)) in enumerate(b_items):
                u_2d, st.m = triton_quant_nesterov_2d(g, st.m, st.step, seed, out=(u_stack[bi] if r <= c else u_tmp))
                if r > c:
                    u_stack[bi].copy_(u_2d.reshape(r, c).T)
            coeffs = b_items[0][2].remez_coeffs
            assert coeffs is not None
            q_b = (polar_express_remez3_batch_torch(u_stack, coeffs, u=u, use_bf16=use_bf16) if b_sz > 1
                   else _st.polar_express_remez3_fast_torch(u_stack[0], coeffs, u=u, use_bf16=use_bf16).unsqueeze(0))
            for (p, _g, st, p_st, (r, c)), sl in zip(b_items, q_b.unbind(0), strict=True):
                p_st["last_tau_mat"] = st.tau_m
                q_out = (sl.T if r > c else sl).reshape(p.shape)
                pg, qg, sg = by_dev_dt.setdefault((dev, p.dtype), ([], [], []))
                pg.append(p)
                qg.append(q_out if q_out.dtype == p.dtype else q_out.to(p.dtype))
                sg.append(-lr * math.sqrt(max(1.0, float(r) / float(c))))
        for (dev, _dt), (p_grp, q_grp, s_grp) in by_dev_dt.items():
            if dev.type in ("cuda", "cpu", "mps", "xpu"):
                torch._foreach_mul_(p_grp, 1.0 - lr * weight_decay) if weight_decay > 0.0 else None
                torch._foreach_add_(p_grp, torch._foreach_mul(q_grp, s_grp))
            else:
                for p, q_t, sc_v in zip(p_grp, q_grp, s_grp, strict=True):
                    p.mul_(1.0 - lr * weight_decay) if weight_decay > 0.0 else None
                    p.add_(q_t, alpha=sc_v)
