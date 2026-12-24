"""compact-Gram Triton controller for exact multi-step FP32/BF16 parity with torch_fused_step."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.torch_control import cat_sel, homeostasis_scalar, qv_torch
from gnco_1m.fused.torch_push import push_gram_torch
from gnco_1m.fused.torch_step_math import compact_m_torch, rel_scale_f, torch
from gnco_1m.fused.triton_helpers import triton_u_comb
from gnco_1m.fused.triton_ref import triton_scalar_control
from gnco_1m.fused.wall_math import cubic_hermite_f, wall_eff_radius_f, wall_observe_f, wall_on_accept_f


def triton_control_and_u_comb(
    s_vals: list[float], loss_val: float, st: Any, g_f: Any, n: int, u: float,
) -> tuple[float, float, float, float, int, Any]:
    """Dispatches zero-op fast path (count==0 & y==0) or full compact-Gram control + u_comb."""
    if st.step == 0 or (st.count == 0 and s_vals[4] <= u * u):
        cp, cg, sc, pd, rb = triton_scalar_control(s_vals, loss_val, st, n, u)
        return cp, cg, sc, pd, rb, None
    assert torch is not None
    dev = g_f.device
    x_sq, g_sq, gp_sq, s_sq, y_sq, sy, g_gp, p_sq, p_g = s_vals[:9]
    s_gp = s_vals[9] if len(s_vals) >= 10 else 0.0
    x_n, g_n = math.sqrt(max(x_sq, 0.0)), math.sqrt(max(g_sq, 0.0))
    will_reject = max(loss_val - st.f_ref, 0.0) > st.last_energy
    cos_sy = max(-1.0, min(1.0, sy / max(math.sqrt(max(s_sq * y_sq, 0.0)), u)))
    cos_g = max(-1.0, min(1.0, g_gp / max(math.sqrt(max(gp_sq * g_sq, 0.0)), u)))
    coh_ct, tau_nc = 0.5 * (cos_g + 1.0), max(0.0, min(1.0, -cos_sy))
    tau_saddle = tau_nc if (cos_sy < 0.0 and g_sq <= gp_sq) else 0.0
    trap_q = s_gp + 0.5 * sy
    g_sc = 0.5 * (math.sqrt(max(gp_sq, 0.0)) + g_n) * math.sqrt(max(s_sq, 0.0))
    fp_b = 8.0 * u * (abs(st.f_prev) + abs(loss_val) + abs(trap_q) + g_sc)
    anh_e = max(abs((loss_val - st.f_prev) - trap_q) - fp_b, 0.0)
    tau_glass = max(0.0, min(1.0, anh_e / (g_sc + abs(trap_q) + fp_b + u))) if math.isfinite(st.f_prev) else 0.0
    fin_p, f_mag = math.isfinite(st.f_prev), max(abs(loss_val), abs(st.f_prev), u)
    tau_fp = 1.0 if (fin_p and abs(loss_val - st.f_prev) <= 2.0 * u * f_mag and g_sc > u * f_mag) else 0.0
    l_t = math.sqrt(max(y_sq / s_sq, 0.0)) if s_sq > u * u else 0.0
    st.wall_tau_g, st.wall_l = wall_observe_f(st.wall_tau_g, st.wall_l, tau_glass, l_t, not will_reject)
    y = g_f - st.g_prev
    us_s, uy_s, us_y, uy_y = st.s_buf @ st.s_prev, st.y_buf @ st.s_prev, st.s_buf @ y, st.y_buf @ y
    us_p, uy_p, us_g, uy_g = st.s_buf @ st.p, st.y_buf @ st.p, st.s_buf @ g_f, st.y_buf @ g_f
    us_gp, uy_gp = st.s_buf @ st.g_prev, st.y_buf @ st.g_prev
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
    g_snr, snr_thr, iso_var = abs(cos_g) * math.sqrt(float(n)), max(math.sqrt(math.log(n + 2)), 2.0), 1.0 / max(n, 1)
    grad_coh = g_snr > snr_thr
    secant_clean = (
        cos_sy > max(math.sqrt(u), tau_glass) and tau_fp == 0.0
        and (tau_glass <= iso_var or (tau_glass < 0.5 and cos_sy > 2.0 * tau_glass and g_snr > snr_thr))
    )
    cubic_alpha, kappa = cubic_hermite_f(st.f_prev, loss_val, s_gp, s_gp + sy, u), 1.0
    if not will_reject:
        pushed = (grad_coh or secant_clean) and push_gram_torch(
            st, y, g_f, s_sq, y_sq, sy, cos_sy, us_s, uy_s, us_y, uy_y,
            us_p, uy_p, us_g, uy_g, us_gp, uy_gp, tau_glass, u,
        )
        m_n, gu_n, ord_n = compact_m_torch(st, u)
        if pushed and k_old > u and ord_n:
            q_n, v_n = qv_torch(st.gamma_0, p_sq, cat_sel(us_p, uy_p, ord_n, dev), m_n, gu_n, u)
            kappa = rel_scale_f(k_old, q_n, v_n, c_ref, u) or 1.0
        homeostasis_scalar(
            st, x_n, g_n, s_sq, y_sq, sy, cos_sy, coh_ct, chi_pre, grad_coh, 0.0, u,
            secant_clean, pushed, tau_glass, tau_fp, tau_nc,
        )
    eta_noise = max(math.sqrt(st.eta * max(x_n, 1.0) / max(g_n, u)), st.eta)
    eta_eff = (eta_noise if (not grad_coh and g_n > u) else st.eta) if st.count == 0 else st.alpha_pre
    dt_s, r_glob, s_norm = math.sqrt(max(eta_eff, u)), max(x_n, 1.0) * 2.0, math.sqrt(max(s_sq, 0.0))
    is_stoch = (st.count == 0) and (not grad_coh)
    r_eff = (
        r_glob if is_stoch
        else wall_eff_radius_f(st.wall_tau_g, st.wall_l, st.wall_r_cap, r_glob, s_norm, g_n, l_t, u)
    )
    c_spd, m_eff = r_eff / max(dt_s, u), max(math.ceil(math.log2(n + 2)), 2.0)
    if (st.count > 0) and (tau_saddle == 0.0) and (st.wall_tau_g < 0.5 / m_eff):
        hd, cp, cg = 1.0, 0.0, -dt_s
    else:
        damp_arg = ((1.0 - tau_saddle) + 0.5 * (1.0 - coh_ct)) * math.sqrt(max(lam_pre, 0.0)) * dt_s
        hd = math.exp(-damp_arg)
        cp, cg = hd * kappa, -dt_s
    m_cur, gu_cur, ord_c = compact_m_torch(st, u)
    pm_sq = max(cp * cp * p_sq + 2.0 * cp * cg * p_g + cg * cg * g_sq, 0.0)
    if ord_c:
        up_m = cp * cat_sel(us_p, uy_p, ord_c, dev) + cg * cat_sel(us_g, uy_g, ord_c, dev)
        q_m, v_m = qv_torch(st.gamma_0, pm_sq, up_m, m_cur, gu_cur, u)
    else:
        q_m, v_m = st.gamma_0 * pm_sq, (st.gamma_0**2) * pm_sq
    step_sc = dt_s / math.sqrt(1.0 + v_m / max(c_spd * c_spd, u * u))
    q_e, v_e = q_m * hd * hd, v_m * hd * hd
    k_e = q_e / (math.sqrt(1.0 + v_e / max(c_spd * c_spd, u * u)) + 1.0)
    if loss_val < st.f_ref:
        st.last_energy += st.f_ref - loss_val
        st.f_ref, u_pot = loss_val, 0.0
    else:
        u_pot = max(loss_val - st.f_ref, 0.0)
    gam_zh = (1.0 - 1.0 / m_eff) if tau_glass <= u else (1.0 - 1.0 / m_eff) * (1.0 - 0.5 * (1.0 + cos_sy))
    if u_pot + k_e <= st.last_energy:
        q_new = gam_zh * st.zh_q + 1.0
        st.last_energy = (gam_zh * st.zh_q * st.last_energy + u_pot + k_e) / q_new
        st.zh_q, st.reservoir_b, beta_sh = q_new, max(st.last_energy - (u_pot + k_e), 0.0), 1.0
        st.wall_r_cap = wall_on_accept_f(st.wall_r_cap, r_glob)
        return cp, cg, step_sc, hd * beta_sh, 0, triton_u_comb(st, g_f, cp, cg, 0, u)
    if u_pot <= st.last_energy:
        st.reservoir_b = 0.0
        beta_sh = max(0.0, min(1.0, rel_scale_f(max(st.last_energy - u_pot, 0.0), q_e, v_e, c_spd, u)))
        st.wall_r_cap = wall_on_accept_f(st.wall_r_cap, r_glob)
        return cp, cg, step_sc, hd * beta_sh, 0, triton_u_comb(st, g_f, cp, cg, 0, u)
    omega = max((u_pot - st.last_energy) / max(st.last_energy, u), 0.0)
    brake = (1.0 / (1.0 + omega)) if is_stoch else (1.0 / (1.0 + math.log1p(omega)))
    is_wall = (tau_glass >= 0.5) or (tau_glass > math.sqrt(u) and omega > 1.0)
    st.eta, st.reservoir_b = st.eta * brake, 0.0
    if is_wall or is_stoch:
        st.alpha_pre = max(st.alpha_pre * brake, u)
    if (not is_stoch) and (not is_wall):
        return 0.0, 0.0, cubic_alpha, 0.0, 1, st.s_prev
    s_lim = max(0.5 * s_norm, u) if is_stoch else max(min(brake, 0.5) * s_norm, u)
    if not is_stoch:
        st.wall_r_cap = s_lim
    u_rb = triton_u_comb(st, g_f, 0.0, -1.0, 1, u)
    bg_p = (st.gamma_0 * st.g_prev - u_rb) if u_rb is not None else (st.gamma_0 * st.g_prev)
    bt_eta = st.eta if st.count == 0 else st.alpha_pre
    bt_sc = bt_eta * min(s_lim / max(bt_eta * float(torch.linalg.norm(bg_p)), u), 1.0)
    return 0.0, -1.0, bt_sc, 0.0, 1, u_rb
