"""Batched torch.bmm/baddbmm Remez-3 + _foreach multi-tensor stochastic step."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from gnco_1m.fused.spectral_device_jax import mat2d_shape
from gnco_1m.fused.stochastic_torch import StochasticTorchState, stochastic_torch_step
from gnco_1m.fused.stochastic_torch_foreach import step_1d_foreach, step_2d_foreach
from gnco_1m.fused.torch_step_math import _device_supports_fp64, torch

__all__ = ["polar_express_remez3_batch_torch", "stochastic_torch_group_step", "tau_mat_batch_torch"]


def _can_foreach(dev: Any) -> bool:
    return bool(dev.type in ("cuda", "cpu", "mps", "xpu"))


def tau_mat_batch_torch(mat_b: Any, u: float) -> Any:
    """Per-slice NaN/Inf/overflow-isolated batched tau_mat on [B, r, c] (r <= c)."""
    assert torch is not None
    b_sz, r, c = mat_b.shape
    if r < 2 or c < 2:
        return torch.zeros((b_sz,), device=mat_b.device, dtype=mat_b.dtype)
    m = mat_b if r <= c else mat_b.transpose(1, 2)
    pf = float(m.shape[1])
    ones = torch.ones((b_sz, 1, 1), device=m.device, dtype=m.dtype)
    zeros = torch.zeros_like(m)
    max_abs = m.abs().amax(dim=(1, 2), keepdim=True)
    fin_m = torch.isfinite(max_abs) & (max_abs > u)
    ms = torch.where(fin_m, m / torch.where(fin_m, max_abs, ones), zeros)
    a0 = torch.bmm(ms, ms.transpose(1, 2))
    diag = torch.diagonal(a0, dim1=1, dim2=2)
    tr_a, tr_a2, diag_sq = diag.sum(dim=1), (a0 * a0).sum(dim=(1, 2)), (diag * diag).sum(dim=1)
    valid = fin_m.reshape(b_sz) & torch.isfinite(tr_a) & torch.isfinite(tr_a2) & (tr_a > u) & (tr_a2 > u)
    tr_a_s, tr_a2_s = tr_a.clamp(min=u), tr_a2.clamp(min=u)
    phi_rank = torch.clamp((pf / (pf - 1.0)) * (1.0 - tr_a2_s / (tr_a_s * tr_a_s)), 0.0, 1.0)
    phi_aniso = torch.sqrt(torch.clamp(1.0 - (tr_a_s * tr_a_s) / (pf * tr_a2_s), min=0.0))
    phi_coup = torch.sqrt(torch.clamp(1.0 - diag_sq / tr_a2_s, min=0.0))
    raw = torch.clamp((phi_rank * phi_aniso * phi_coup) ** (1.0 / 3.0), 0.0, 1.0)
    return torch.where(valid, raw, torch.zeros_like(raw))


def polar_express_remez3_batch_torch(
    mat_b: Any, coeffs: tuple[tuple[float, float], ...], u: float, use_bf16: bool = False,
) -> Any:
    """Per-slice NaN/Inf/subnormal-isolated batched 4-iter Remez-3 on [B, r, c] (r <= c)."""
    assert torch is not None
    b_sz = mat_b.shape[0]
    ones = torch.ones((b_sz, 1, 1), device=mat_b.device, dtype=mat_b.dtype)
    zeros = torch.zeros_like(mat_b)
    max_abs = mat_b.abs().amax(dim=(1, 2), keepdim=True)
    fin_m = torch.isfinite(max_abs) & (max_abs > u)
    x_s = torch.where(fin_m, mat_b / torch.where(fin_m, max_abs, ones), zeros)
    nrm_s = torch.linalg.vector_norm(x_s, dim=(1, 2), keepdim=True)
    valid = fin_m & torch.isfinite(nrm_s) & (nrm_s > u)
    x = torch.where(valid, x_s, zeros) / (torch.where(valid, nrm_s, ones) * (1.01 if use_bf16 else 1.0))
    if use_bf16:
        x = x.to(torch.bfloat16)
    for ak, bk in coeffs:
        y = torch.bmm(x, x.transpose(1, 2))
        x = torch.baddbmm(x, y, x, beta=ak, alpha=bk)
    return x


def _refresh_tau_batched(refresh_items: list[tuple[Any, Any, StochasticTorchState, tuple[int, int], Any]]) -> None:
    assert torch is not None
    buckets: dict[
        tuple[int, int, Any, Any], list[tuple[Any, Any, StochasticTorchState, tuple[int, int]]]
    ] = defaultdict(list)
    for p, g, st, dims, dev in refresh_items:
        r, c = dims
        buckets[(min(r, c), max(r, c), g.dtype, dev)].append((p, g, st, dims))
    by_dev: dict[Any, tuple[list[Any], list[StochasticTorchState]]] = {}
    for (_sr, _sc, w_dt, dev), items in buckets.items():
        u = float(torch.finfo(w_dt).eps)
        mats = []
        for _p, g, st, (r, c) in items:
            m2 = (g + 0.95 * st.m).reshape(r, c)
            mats.append(m2.T if r > c else m2)
        taus = tau_mat_batch_torch(torch.stack(mats, dim=0), u)
        ts_list, st_list = by_dev.setdefault(dev, ([], []))
        ts_list.append(taus.to(torch.float32))
        st_list.extend(it[2] for it in items)
    for ts_list, st_list in by_dev.values():
        vals = torch.cat(ts_list, dim=0).tolist()
        for st, tv in zip(st_list, vals, strict=True):
            st.tau_m = float(tv)
            st.is_coupled_2d = st.tau_m > 0.1


def stochastic_torch_group_step(
    params: list[Any], state_map: dict[Any, dict[str, Any]], lr: float = 2e-2, weight_decay: float = 0.0,
) -> None:
    """Batched bmm/baddbmm Remez-3 + _foreach multi-tensor step (1 .tolist() sync / 32 steps)."""
    assert torch is not None, "PyTorch is not installed"
    entries: list[tuple[Any, Any, StochasticTorchState, dict[str, Any], tuple[int, int] | None]] = []
    refresh: list[tuple[Any, Any, StochasticTorchState, tuple[int, int], Any]] = []
    with torch.no_grad():
        for p in params:
            grad = getattr(p, "grad", None)
            if grad is None or not getattr(p, "requires_grad", True):
                continue
            p_st = state_map.setdefault(p, {})
            if not _can_foreach(p.device):
                stochastic_torch_step(p, grad, p_st, lr=lr, weight_decay=weight_decay)
                continue
            w_dt = torch.float64 if (p.dtype == torch.float64 and _device_supports_fp64(p.device)) else torch.float32
            if "stoch_state" not in p_st:
                p_st["stoch_state"] = StochasticTorchState(m=torch.zeros(p.shape, device=p.device, dtype=w_dt))
            st: StochasticTorchState = p_st["stoch_state"]
            st.step += 1
            g = torch.nan_to_num(grad.detach().to(w_dt), nan=0.0, posinf=0.0, neginf=0.0)
            dims = mat2d_shape(tuple(p.shape))
            entries.append((p, g, st, p_st, dims))
            if dims is not None and (st.is_coupled_2d is None or (st.step % 32 == 0)):
                refresh.append((p, g, st, dims, p.device))
        if refresh:
            _refresh_tau_batched(refresh)
        c2d: dict[
            tuple[Any, Any], list[tuple[Any, Any, StochasticTorchState, dict[str, Any], tuple[int, int]]]
        ] = defaultdict(list)
        c1d: dict[tuple[Any, Any], list[tuple[Any, Any, StochasticTorchState, dict[str, Any]]]] = defaultdict(list)
        for p, g, st, p_st, dims in entries:
            if dims is not None and st.is_coupled_2d:
                c2d[(g.dtype, p.device)].append((p, g, st, p_st, dims))
            else:
                c1d[(g.dtype, p.device)].append((p, g, st, p_st))
        step_2d_foreach(c2d, lr, weight_decay, polar_express_remez3_batch_torch)
        step_1d_foreach(c1d, lr, weight_decay)
