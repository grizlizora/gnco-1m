"""helper: _foreach multi-tensor 2D Remez-3 and 1D bias-corrected RMS updates."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from gnco_1m.fused.stochastic_torch import (
    StochasticTorchState,
    polar_express_remez3_fast_torch,
    remez3_schedule_py,
)
from gnco_1m.fused.torch_step_math import torch

__all__ = ["step_1d_foreach", "step_2d_foreach"]


def step_2d_foreach(
    c2d: dict[tuple[Any, Any], list[tuple[Any, Any, StochasticTorchState, dict[str, Any], tuple[int, int]]]],
    lr: float,
    weight_decay: float,
    batch_fn: Any,
) -> None:
    """Executes batched 2D Nesterov + orientation-merged bmm Remez-3 + _foreach param updates."""
    assert torch is not None
    for (w_dt, _dev), items in c2d.items():
        u = float(torch.finfo(w_dt).eps)
        m_list, g_list = [it[2].m for it in items], [it[1] for it in items]
        torch._foreach_mul_(m_list, 0.95)
        torch._foreach_add_(m_list, g_list)
        u_list = torch._foreach_add(g_list, m_list, alpha=0.95)

        buckets: dict[
            tuple[int, int, bool],
            list[tuple[int, Any, Any, StochasticTorchState, tuple[int, int]]],
        ] = defaultdict(list)
        for idx, ((p, _g, st, _pst, (r, c)), u_ten) in enumerate(zip(items, u_list, strict=True)):
            if st.remez_coeffs is None:
                can_bf16 = p.is_cuda and p.dtype != torch.float64 and torch.cuda.is_bf16_supported()
                st.use_bf16 = bool(can_bf16)
                st.remez_coeffs = remez3_schedule_py(
                    min(r, c), tau_noise=0.1, k_iters=4, u=u, safety=(1.01 if st.use_bf16 else 1.0),
                )
            buckets[(min(r, c), max(r, c), st.use_bf16)].append((idx, p, u_ten, st, (r, c)))

        q_out: list[Any] = [None] * len(items)
        for (_sr, _sc, use_bf16), b_items in buckets.items():
            if len(b_items) > 1:
                coeffs = b_items[0][3].remez_coeffs
                assert coeffs is not None
                mats = [
                    u_t.reshape(r, c).T if r > c else u_t.reshape(r, c)
                    for _i, _p, u_t, _st, (r, c) in b_items
                ]
                q_b = batch_fn(torch.stack(mats, dim=0), coeffs, u=u, use_bf16=use_bf16)
                if q_b.dtype != w_dt:
                    q_b = q_b.to(w_dt)
                for (idx, p, _u_t, _st, (r, c)), sl in zip(b_items, q_b.unbind(0), strict=True):
                    q_out[idx] = (sl.T if r > c else sl).reshape(p.shape)
            else:
                idx, p, u_t, st, (r, c) = b_items[0]
                assert st.remez_coeffs is not None
                q2 = polar_express_remez3_fast_torch(
                    u_t.reshape(r, c), st.remez_coeffs, u=u, use_bf16=st.use_bf16,
                )
                q_out[idx] = q2.reshape(p.shape)

        by_dt: dict[Any, tuple[list[Any], list[Any], list[float]]] = {}
        for (p, _g, st, p_st, (r, c)), q_t in zip(items, q_out, strict=True):
            p_st["last_tau_mat"] = st.tau_m
            pg, qg, sg = by_dt.setdefault(p.dtype, ([], [], []))
            pg.append(p)
            qg.append(q_t if q_t.dtype == p.dtype else q_t.to(p.dtype))
            sg.append(-lr * math.sqrt(max(1.0, float(r) / float(c))))
        for p_grp, q_grp, s_grp in by_dt.values():
            if weight_decay > 0.0:
                torch._foreach_mul_(p_grp, 1.0 - lr * weight_decay)
            torch._foreach_add_(p_grp, torch._foreach_mul(q_grp, s_grp))


def step_1d_foreach(
    c1d: dict[tuple[Any, Any], list[tuple[Any, Any, StochasticTorchState, dict[str, Any]]]],
    lr: float,
    weight_decay: float,
) -> None:
    """Executes _foreach 1D/uncoupled bias-corrected RMS updates with zero syncs."""
    assert torch is not None
    beta1, beta2 = 0.9, 0.99
    for (w_dt, _dev), items in c1d.items():
        m_list: list[Any] = []
        v_list: list[Any] = []
        g_list: list[Any] = []
        eps_list: list[float] = []
        step_list: list[float] = []
        wd_list: list[float] = []
        for p, g, st, p_st in items:
            st.v = torch.zeros_like(st.m) if st.v is None else st.v
            m_list.append(st.m)
            v_list.append(st.v)
            g_list.append(g)
            bc1, sqrt_bc2 = 1.0 - beta1**st.step, math.sqrt(1.0 - beta2**st.step)
            lr_1d = lr / (1.0 + math.log(max(p.numel(), 2)))
            eps_list.append(1e-8 * sqrt_bc2)
            step_list.append(-lr_1d * sqrt_bc2 / bc1)
            wd_list.append(1.0 - lr_1d * weight_decay)
            p_st["last_tau_mat"] = st.tau_m

        torch._foreach_mul_(m_list, beta1)
        torch._foreach_add_(m_list, g_list, alpha=1.0 - beta1)
        torch._foreach_mul_(v_list, beta2)
        torch._foreach_addcmul_(v_list, g_list, g_list, value=1.0 - beta2)
        denom = torch._foreach_sqrt(v_list)
        torch._foreach_add_(denom, eps_list)

        by_dt: dict[Any, tuple[list[Any], list[Any], list[Any], list[float], list[float]]] = {}
        for (p, _g, _st, _pst), mt, dt, ss, ws in zip(items, m_list, denom, step_list, wd_list, strict=True):
            pg, mg, dg, sg, wg = by_dt.setdefault(p.dtype, ([], [], [], [], []))
            pg.append(p)
            mg.append(mt)
            dg.append(dt)
            sg.append(ss)
            wg.append(ws)
        for p_dt, (p_grp, m_grp, d_grp, s_grp, w_grp) in by_dt.items():
            if weight_decay > 0.0:
                torch._foreach_mul_(p_grp, w_grp)
            if p_dt == w_dt:
                torch._foreach_addcdiv_(p_grp, m_grp, d_grp, s_grp)
            else:
                upd = torch._foreach_div(m_grp, d_grp)
                torch._foreach_mul_(upd, s_grp)
                torch._foreach_add_(p_grp, [ut.to(p_dt) for ut in upd])
