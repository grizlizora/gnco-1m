"""Zero-CPU-copy PyTorch 2-pass fused step (MPS/CUDA/CPU) matching Rust CoreEngine."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.torch_control import cat_sel, frenet_wk_torch, homeostasis_scalar, qv_torch, schmitt_p4_torch
from gnco_1m.fused.torch_pass2 import torch_pass2_update
from gnco_1m.fused.torch_push import push_gram_torch
from gnco_1m.fused.torch_step_math import (
    HAS_TORCH,
    FusedTorchState,
    compact_m_torch,
    philox_bf16_sr_add,
    rel_scale_f,
    torch,
    torch_init_state,
)
from gnco_1m.fused.wall_math import cubic_hermite_f, wall_observe_f

__all__ = ["HAS_TORCH", "FusedTorchState", "philox_bf16_sr_add", "torch_fused_step", "torch_init_state"]


def torch_fused_step(param: Any, grad: Any, loss_val: float, st: FusedTorchState, seed: int = 42) -> tuple[Any, bool]:
    """Zero-CPU-copy 2-pass device step updating param in-place; returns (s_actual, escape_poll_due)."""
    assert torch is not None, "PyTorch is not installed"
    if param.numel() == 0:
        return param.detach().reshape(-1).clone(), False
    work_dt, dev = st.p.dtype, st.p.device
    u = float(torch.finfo(work_dt).eps)
    x, g = param.detach().reshape(-1).to(work_dt), grad.detach().reshape(-1).to(work_dt)
    d, y = x.numel(), g - st.g_prev
    x_sq, g_sq, gp_sq = float(torch.dot(x, x)), float(torch.dot(g, g)), float(torch.dot(st.g_prev, st.g_prev))
    s_sq, y_sq, p_sq = float(torch.dot(st.s_prev, st.s_prev)), float(torch.dot(y, y)), float(torch.dot(st.p, st.p))
    sy, g_gp = float(torch.dot(st.s_prev, y)), float(torch.dot(g, st.g_prev))
    s_gp = float(torch.dot(st.s_prev, st.g_prev))
    us_s, uy_s, us_y, uy_y = st.s_buf @ st.s_prev, st.y_buf @ st.s_prev, st.s_buf @ y, st.y_buf @ y
    us_p, uy_p, us_g, uy_g = st.s_buf @ st.p, st.y_buf @ st.p, st.s_buf @ g, st.y_buf @ g
    us_gp, uy_gp = st.s_buf @ st.g_prev, st.y_buf @ st.g_prev
    x_n, g_n = math.sqrt(max(x_sq, 0.0)), math.sqrt(max(g_sq, 0.0))
    scale_x = max(x_n, 1.0 / math.sqrt(float(d)))
    grad_coh, w_k, tau_glass, l_t, cubic_alpha = True, 1.0, 0.0, 0.0, 0.5
    if st.step == 0:
        st.eta = 0.25 * scale_x / g_n if g_n > u else 0.5
        st.f_ref, st.last_energy = loss_val, 0.25 * g_n * scale_x
        st.reservoir_b, st.zh_q = st.last_energy, 1.0
        lam_pre, cos_sy, coh_ct, tau_saddle, pi_3, kappa = 0.0, 1.0, 1.0, 0.0, 0.0, 1.0
    else:
        will_reject = max(loss_val - st.f_ref, 0.0) > st.last_energy
        tau_fr, w_k = frenet_wk_torch(st, s_sq, u)
        cos_sy = max(-1.0, min(1.0, sy / max(math.sqrt(max(s_sq * y_sq, 0.0)), u)))
        cos_g = max(-1.0, min(1.0, g_gp / max(math.sqrt(max(gp_sq * g_sq, 0.0)), u)))
        coh_ct, tau_noise = 0.5 * (cos_g + w_k * tau_fr), 0.5 * (1.0 - tau_fr)
        tau_nc = max(0.0, min(1.0, -cos_sy))
        tau_saddle = tau_nc if (cos_sy < 0.0 and g_sq <= gp_sq) else 0.0
        trap_q = s_gp + 0.5 * sy
        g_sc = 0.5 * (math.sqrt(max(gp_sq, 0.0)) + g_n) * math.sqrt(max(s_sq, 0.0))
        fp_b = 8.0 * u * (abs(st.f_prev) + abs(loss_val) + abs(trap_q) + g_sc)
        anh_e = max(abs((loss_val - st.f_prev) - trap_q) - fp_b, 0.0)
        tau_glass = max(0.0, min(1.0, anh_e / (g_sc + abs(trap_q) + fp_b + u)))
        f_mag = max(abs(loss_val), abs(st.f_prev), u)
        tau_fp = 1.0 if (abs(loss_val - st.f_prev) <= 2.0 * u * f_mag and g_sc > u * f_mag) else 0.0
        l_t = math.sqrt(max(y_sq / s_sq, 0.0)) if s_sq > u * u else 0.0
        st.wall_tau_g, st.wall_l = wall_observe_f(st.wall_tau_g, st.wall_l, tau_glass, l_t, not will_reject)
        m_o, gu_o, ord_o = compact_m_torch(st, u)
        if ord_o:
            us_o, uy_o = cat_sel(us_s, uy_s, ord_o, dev), cat_sel(us_y, uy_y, ord_o, dev)
            lam_pre = (st.gamma_0 * sy + float(torch.dot(us_o, m_o @ uy_o))) / max(s_sq, u * u) if s_sq > u * u else 0.0
            q_o, v_o = qv_torch(st.gamma_0, p_sq, cat_sel(us_p, uy_p, ord_o, dev), m_o, gu_o, u)
        else:
            lam_pre = (st.gamma_0 * sy) / max(s_sq, u * u) if s_sq > u * u else 0.0
            q_o, v_o = st.gamma_0 * p_sq, (st.gamma_0**2) * p_sq
        eta_u = st.eta if st.count == 0 else st.alpha_pre
        chi_pre, c_ref = 1.0 - eta_u * lam_pre, (max(x_n, 1.0) * 2.0) / math.sqrt(max(eta_u, u))
        k_old = q_o / (math.sqrt(1.0 + v_o / max(c_ref * c_ref, u * u)) + 1.0)
        g_snr = abs(cos_g) * math.sqrt(float(d))
        snr_thr, iso_var = max(math.sqrt(math.log(d + 2)), 2.0), 1.0 / max(d, 1)
        grad_coh = g_snr > snr_thr or (g_snr > 0.5 and tau_fr > 0.5 and tau_fr < 1.0 - math.sqrt(u))
        secant_clean = (
            cos_sy > max(math.sqrt(u), tau_glass) and tau_fp == 0.0
            and (tau_glass <= iso_var or (tau_glass < 0.5 and cos_sy > 2.0 * tau_glass and g_snr > snr_thr))
        )
        cubic_alpha = cubic_hermite_f(st.f_prev, loss_val, s_gp, s_gp + sy, u)
        kappa = 1.0
        if not will_reject:
            pushed = (grad_coh or secant_clean) and push_gram_torch(
                st, y, g, s_sq, y_sq, sy, cos_sy, us_s, uy_s, us_y, uy_y,
                us_p, uy_p, us_g, uy_g, us_gp, uy_gp, tau_glass, u,
            )
            m_n, gu_n, ord_n = compact_m_torch(st, u)
            if pushed and k_old > u and ord_n:
                q_n, v_n = qv_torch(st.gamma_0, p_sq, cat_sel(us_p, uy_p, ord_n, dev), m_n, gu_n, u)
                kappa = rel_scale_f(k_old, q_n, v_n, c_ref, u) or 1.0
            homeostasis_scalar(
                st, x_n, g_n, s_sq, y_sq, sy, cos_sy, coh_ct, chi_pre, grad_coh, tau_noise, u,
                secant_clean, pushed, tau_glass, tau_fp, tau_nc,
            )
        pi_3 = schmitt_p4_torch(st, chi_pre, tau_fr, u)
    return torch_pass2_update(
        param, x, g, loss_val, st, us_p, uy_p, us_g, uy_g, us_gp, uy_gp, x_n, g_n, s_sq,
        lam_pre, cos_sy, coh_ct, tau_glass, tau_saddle, l_t, cubic_alpha, pi_3, w_k, grad_coh, kappa, u, seed,
    )
