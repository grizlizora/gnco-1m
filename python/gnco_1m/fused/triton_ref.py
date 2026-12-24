"""Pure-Python/NumPy deterministic 2-stage chunked reduction & CUDA Triton scalar controller."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _two_stage_reduce_ref(
    x: Any, g: Any, g_prev: Any, s_prev: Any, p: Any,
    block_size: int = 1024, block_r: int = 1024,
) -> np.ndarray:
    """Exact 2-stage chunked reduction reference matching pass1_reduce + control_1cta for any d."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    gv = np.asarray(g, dtype=np.float64).ravel()
    gpv = np.asarray(g_prev, dtype=np.float64).ravel()
    sv = np.asarray(s_prev, dtype=np.float64).ravel()
    pv = np.asarray(p, dtype=np.float64).ravel()
    yv = gv - gpv
    n = xv.shape[0]
    n_blocks = (n + block_size - 1) // block_size
    partials = np.zeros((n_blocks, 10), dtype=np.float64)
    for b in range(n_blocks):
        lo, hi = b * block_size, min((b + 1) * block_size, n)
        partials[b, 0] = float(np.sum(xv[lo:hi] * xv[lo:hi]))
        partials[b, 1] = float(np.sum(gv[lo:hi] * gv[lo:hi]))
        partials[b, 2] = float(np.sum(gpv[lo:hi] * gpv[lo:hi]))
        partials[b, 3] = float(np.sum(sv[lo:hi] * sv[lo:hi]))
        partials[b, 4] = float(np.sum(yv[lo:hi] * yv[lo:hi]))
        partials[b, 5] = float(np.sum(sv[lo:hi] * yv[lo:hi]))
        partials[b, 6] = float(np.sum(gv[lo:hi] * gpv[lo:hi]))
        partials[b, 7] = float(np.sum(pv[lo:hi] * pv[lo:hi]))
        partials[b, 8] = float(np.sum(pv[lo:hi] * gv[lo:hi]))
        partials[b, 9] = float(np.sum(sv[lo:hi] * gpv[lo:hi]))
    scalars = np.zeros(10, dtype=np.float64)
    for off in range(0, n_blocks, block_r):
        scalars += np.sum(partials[off : min(off + block_r, n_blocks)], axis=0)
    return scalars


def triton_scalar_control(
    s_vals: list[float], loss_val: float, st: Any, n: int, u: float,
    w_k: float = 1.0, tau_fr: float = 1.0, pi_3: float = 0.0,
) -> tuple[float, float, float, float, int]:
    """Computes (cp, cg, step_scale, p_damp, rollback_flag) matching torch_control + torch_pass2."""
    from gnco_1m.fused.torch_control import homeostasis_scalar
    from gnco_1m.fused.torch_step_math import rel_scale_f
    from gnco_1m.fused.wall_math import wall_eff_radius_f, wall_observe_f, wall_on_accept_f

    x_sq, g_sq, gp_sq, s_sq, y_sq, sy, g_gp, p_sq, p_g = s_vals[:9]
    s_gp = s_vals[9] if len(s_vals) >= 10 else 0.0
    x_n, g_n = math.sqrt(max(x_sq, 0.0)), math.sqrt(max(g_sq, 0.0))
    will_reject = st.step > 0 and max(loss_val - st.f_ref, 0.0) > st.last_energy
    tau_glass, l_t = 0.0, 0.0
    if st.step == 0:
        scale_x = max(x_n, 1.0 / math.sqrt(float(n)))
        st.eta = 0.25 * scale_x / g_n if g_n > u else 0.5
        st.f_ref, st.last_energy = loss_val, 0.25 * g_n * scale_x
        st.reservoir_b, st.zh_q = st.last_energy, 1.0
        cos_sy, coh_ct, tau_saddle, lam, grad_coh = 1.0, 1.0, 0.0, 0.0, True
    else:
        cos_sy = max(-1.0, min(1.0, sy / max(math.sqrt(max(s_sq * y_sq, 0.0)), u)))
        cos_g = max(-1.0, min(1.0, g_gp / max(math.sqrt(max(gp_sq * g_sq, 0.0)), u)))
        coh_ct, tau_noise = 0.5 * (cos_g + w_k * tau_fr), 0.5 * (1.0 - tau_fr)
        tau_saddle = -cos_sy if (cos_sy < 0.0 and g_sq <= gp_sq) else 0.0
        lam = (st.gamma_0 * sy) / max(s_sq, u * u) if s_sq > u * u else 0.0
        eta_u = st.eta if st.count == 0 else st.alpha_pre
        chi_pre = 1.0 - eta_u * lam
        g_snr, snr_thr = abs(cos_g) * math.sqrt(float(n)), max(math.sqrt(math.log(n + 2)), 2.0)
        grad_coh = g_snr > snr_thr or (g_snr > 0.5 and tau_fr > 0.5 and tau_fr < 1.0 - math.sqrt(u))
        g_sc = 0.5 * (math.sqrt(max(gp_sq, 0.0)) + g_n) * math.sqrt(max(s_sq, 0.0))
        if math.isfinite(st.f_prev):
            if len(s_vals) >= 10:
                trap_q = s_gp + 0.5 * sy
                fp_b = 8.0 * u * (abs(st.f_prev) + abs(loss_val) + abs(trap_q) + g_sc)
                anh_e = max(abs((loss_val - st.f_prev) - trap_q) - fp_b, 0.0)
                tau_glass = max(0.0, min(1.0, anh_e / (g_sc + abs(trap_q) + fp_b + u)))
            else:
                tau_glass = max(0.0, min(1.0, abs(loss_val - st.f_prev) / (g_sc + abs(loss_val - st.f_prev) + u)))
        l_t = math.sqrt(max(y_sq / s_sq, 0.0)) if s_sq > u * u else 0.0
        st.wall_tau_g, st.wall_l = wall_observe_f(st.wall_tau_g, st.wall_l, tau_glass, l_t, not will_reject)
        if not will_reject:
            homeostasis_scalar(st, x_n, g_n, s_sq, y_sq, sy, cos_sy, coh_ct, chi_pre, grad_coh, tau_noise, u)
    eta_noise = max(math.sqrt(st.eta * max(x_n, 1.0) / max(g_n, u)), st.eta)
    eta_eff = (eta_noise if (not grad_coh and g_n > u) else st.eta) if st.count == 0 else st.alpha_pre
    dt_s, r_glob = math.sqrt(max(eta_eff, u)), max(x_n, 1.0) * 2.0
    s_norm = math.sqrt(max(s_sq, 0.0)) if st.step > 0 else 0.0
    is_stoch = (st.count == 0) and (not grad_coh)
    r_eff = (
        r_glob if is_stoch
        else wall_eff_radius_f(st.wall_tau_g, st.wall_l, st.wall_r_cap, r_glob, s_norm, g_n, l_t, u)
    )
    c_spd = r_eff / max(dt_s, u)
    damp_arg = ((1.0 - tau_saddle) + 0.5 * (1.0 - coh_ct) + 0.25 * pi_3) * math.sqrt(max(lam, 0.0)) * dt_s
    hd = 1.0 if st.step == 0 else math.exp(-damp_arg)
    cp, cg = hd, -dt_s
    pm_sq = max(cp * cp * p_sq + 2.0 * cp * cg * p_g + cg * cg * g_sq, 0.0)
    q_m, v_m = st.gamma_0 * pm_sq, (st.gamma_0**2) * pm_sq
    step_sc = dt_s / math.sqrt(1.0 + v_m / max(c_spd * c_spd, u * u))
    q_e, v_e = q_m * hd * hd, v_m * hd * hd
    k_e = q_e / (math.sqrt(1.0 + v_e / max(c_spd * c_spd, u * u)) + 1.0)
    if loss_val < st.f_ref:
        st.last_energy += st.f_ref - loss_val
        st.f_ref, u_pot = loss_val, 0.0
    else:
        u_pot = max(loss_val - st.f_ref, 0.0)
    m_eff = max(math.ceil(math.log2(n + 2)), 2.0)
    gam_zh = (1.0 - 1.0 / m_eff) if tau_glass <= u else (1.0 - 1.0 / m_eff) * (1.0 - 0.5 * (1.0 + cos_sy) * w_k)
    if u_pot + k_e <= st.last_energy:
        q_new = gam_zh * st.zh_q + 1.0
        st.last_energy = (gam_zh * st.zh_q * st.last_energy + u_pot + k_e) / q_new
        st.zh_q, st.reservoir_b, beta_sh, rb = q_new, max(st.last_energy - (u_pot + k_e), 0.0), 1.0, 0
        st.wall_r_cap = wall_on_accept_f(st.wall_r_cap, r_glob)
    elif u_pot <= st.last_energy:
        st.reservoir_b, rb = 0.0, 0
        beta_sh = max(0.0, min(1.0, rel_scale_f(max(st.last_energy - u_pot, 0.0), q_e, v_e, c_spd, u)))
        st.wall_r_cap = wall_on_accept_f(st.wall_r_cap, r_glob)
    else:
        omega = max((u_pot - st.last_energy) / max(st.last_energy, u), 0.0)
        brake = (1.0 / (1.0 + omega)) if is_stoch else (1.0 / (1.0 + math.log1p(omega)))
        st.eta, st.reservoir_b, beta_sh = st.eta * brake, 0.0, 0.0
        st.alpha_pre = max(st.alpha_pre * brake, u)
        if st.step > 0:
            bt_eta = st.eta if st.count == 0 else st.alpha_pre
            bg_n = max(st.gamma_0 * math.sqrt(max(gp_sq, 0.0)), u)
            s_lim = max(0.5 * s_norm, u) if is_stoch else max(min(brake, 0.5) * s_norm, u)
            bt_sc = bt_eta * min(s_lim / max(bt_eta * bg_n, u), 1.0)
            return 0.0, -1.0, bt_sc, 0.0, 1
        step_sc *= brake
        rb = 0
    return cp, cg, step_sc, hd * beta_sh, rb
