"""Pure-device jax.jit 2-pass fused step engine (zero np.asarray, zero host/Rust callbacks)."""

from __future__ import annotations

from typing import Any

from gnco_1m.fused.jax_state import FusedJaxState, jax_init_state, schmitt_p4_jax
from gnco_1m.fused.jax_step_math import (
    HAS_JAX,
    compact_m_jax,
    frenet_wk_jax,
    gu_block_jax,
    homeostasis_jax,
    jnp,
    quad_qv_jax,
    rel_scale_jax,
)
from gnco_1m.fused.jax_zh_update import jax_pass2_update, jax_push_gram
from gnco_1m.fused.wall_math import cubic_hermite_jax, wall_observe_jax

__all__ = ["HAS_JAX", "FusedJaxState", "jax_fused_step", "jax_init_state"]


def jax_fused_step(x: Any, grad: Any, loss: Any, st: FusedJaxState) -> tuple[Any, FusedJaxState]:
    """Pure-device 2-pass step (TPU/BF16-safe work dtype, zero host/Rust callbacks), jit-safe."""
    assert jnp is not None, "JAX is not installed"
    in_dt, dt, d = x.dtype, st.p.dtype, x.shape[0]
    x, grad = x.astype(dt), grad.astype(dt)
    u = jnp.array(float(jnp.finfo(dt).eps), dtype=dt)
    f_val, y = jnp.asarray(loss, dtype=dt), grad - st.g_prev
    # === PASS 1: Read-only reductions ===
    x_sq, g_sq, gp_sq = jnp.dot(x, x), jnp.dot(grad, grad), jnp.dot(st.g_prev, st.g_prev)
    s_sq, y_sq, p_sq = jnp.dot(st.s_prev, st.s_prev), jnp.dot(y, y), jnp.dot(st.p, st.p)
    sy, g_gp, p_g, s_gp = (
        jnp.dot(st.s_prev, y), jnp.dot(grad, st.g_prev), jnp.dot(st.p, grad), jnp.dot(st.s_prev, st.g_prev),
    )
    us_s, uy_s, us_y, uy_y = st.s_buf @ st.s_prev, st.y_buf @ st.s_prev, st.s_buf @ y, st.y_buf @ y
    us_p, uy_p, us_g, uy_g = st.s_buf @ st.p, st.y_buf @ st.p, st.s_buf @ grad, st.y_buf @ grad
    us_gp, uy_gp = st.s_buf @ st.g_prev, st.y_buf @ st.g_prev
    # === SCALAR CONTROL (zero host sync) ===
    is_step0 = st.step == 0
    x_n, g_n = jnp.sqrt(jnp.maximum(x_sq, 0.0)), jnp.sqrt(jnp.maximum(g_sq, 0.0))
    scale_x = jnp.maximum(x_n, 1.0 / jnp.sqrt(jnp.array(float(d), dtype=dt)))
    eta0 = jnp.where(g_n > u, 0.25 * scale_x / jnp.maximum(g_n, u), jnp.array(0.5, dtype=dt))
    f_ref = jnp.where(is_step0, f_val, st.f_ref)
    last_e = jnp.where(is_step0, 0.25 * g_n * scale_x, st.last_energy)
    zh_q = jnp.where(is_step0, jnp.array(1.0, dtype=dt), st.zh_q)
    will_reject = (~is_step0) & (jnp.maximum(f_val - f_ref, 0.0) > last_e)
    tau_fr, w_k, nd_n, pl_n, ws_n, n_new, has_n_new = frenet_wk_jax(
        st.s_prev, st.s_prev2, st.n_prev, st.net_disp, st.path_len, st.win_steps, st.has_n, st.step, u
    )
    cos_sy_raw = jnp.clip(sy / jnp.maximum(jnp.sqrt(jnp.maximum(s_sq * y_sq, 0.0)), u), -1.0, 1.0)
    cos_sy = jnp.where(is_step0, jnp.array(1.0, dtype=dt), cos_sy_raw)
    cos_g = jnp.clip(g_gp / jnp.maximum(jnp.sqrt(jnp.maximum(gp_sq * g_sq, 0.0)), u), -1.0, 1.0)
    coh_ct = jnp.where(is_step0, jnp.array(1.0, dtype=dt), 0.5 * (cos_g + w_k * tau_fr))
    tau_nc = jnp.where(is_step0, jnp.array(0.0, dtype=dt), jnp.clip(-cos_sy, 0.0, 1.0))
    tau_noise = jnp.where(is_step0, jnp.array(0.0, dtype=dt), 0.5 * (1.0 - tau_fr))
    tau_saddle = jnp.where((~is_step0) & (cos_sy < 0.0) & (g_sq <= gp_sq), -cos_sy, 0.0)
    f_p_safe = jnp.where(is_step0, f_val, st.f_prev)
    trap_q = s_gp + 0.5 * sy
    g_sc = 0.5 * (jnp.sqrt(jnp.maximum(gp_sq, 0.0)) + g_n) * jnp.sqrt(jnp.maximum(s_sq, 0.0))
    fp_b = 8.0 * u * (jnp.abs(f_p_safe) + jnp.abs(f_val) + jnp.abs(trap_q) + g_sc)
    anh_e = jnp.maximum(jnp.abs((f_val - f_p_safe) - trap_q) - fp_b, 0.0)
    tau_glass = jnp.where(is_step0, 0.0, jnp.clip(anh_e / (g_sc + jnp.abs(trap_q) + fp_b + u), 0.0, 1.0))
    f_mag = jnp.maximum(jnp.maximum(jnp.abs(f_val), jnp.abs(f_p_safe)), u)
    tau_fp = jnp.where((~is_step0) & (jnp.abs(f_val - f_p_safe) <= 2.0 * u * f_mag) & (g_sc > u * f_mag), 1.0, 0.0)
    l_t = jnp.where(is_step0 | (s_sq <= u * u), 0.0, jnp.sqrt(jnp.maximum(y_sq / jnp.maximum(s_sq, u * u), 0.0)))
    wall_tg, wall_l = wall_observe_jax(st.wall_tau_g, st.wall_l, tau_glass, l_t, ~will_reject, is_step0)
    m_old, sl_old = compact_m_jax(st.g_sy, st.g_yy, st.valid_mask, st.slots, st.gamma_0, u)
    gu_old = gu_block_jax(st.g_ss, st.g_sy, st.g_yy, sl_old)
    us_o = jnp.concatenate([us_s[sl_old], uy_s[sl_old]])
    uy_o = jnp.concatenate([us_y[sl_old], uy_y[sl_old]])
    up_o = jnp.concatenate([us_p[sl_old], uy_p[sl_old]])
    lam_pre = jnp.where(
        is_step0 | (s_sq <= u * u), 0.0, (st.gamma_0 * sy + jnp.dot(us_o, m_old @ uy_o)) / jnp.maximum(s_sq, u * u)
    )
    eta_u = jnp.where(st.count == 0, jnp.where(is_step0, eta0, st.eta), st.alpha_pre)
    chi_pre, c_ref = 1.0 - eta_u * lam_pre, (jnp.maximum(x_n, 1.0) * 2.0) / jnp.sqrt(jnp.maximum(eta_u, u))
    _, q_old, v_old = quad_qv_jax(st.gamma_0, p_sq, up_o, m_old, gu_old, u)
    k_old = q_old / (jnp.sqrt(1.0 + v_old / jnp.maximum(c_ref * c_ref, u * u)) + 1.0)
    g_snr = jnp.abs(cos_g) * jnp.sqrt(jnp.array(float(d), dtype=dt))
    snr_thr = jnp.maximum(jnp.sqrt(jnp.log(jnp.array(float(d + 2), dtype=dt))), 2.0)
    iso_var = 1.0 / jnp.array(float(max(d, 1)), dtype=dt)
    grad_coh = is_step0 | (g_snr > snr_thr) | ((g_snr > 0.5) & (tau_fr > 0.5) & (tau_fr < 1.0 - jnp.sqrt(u)))
    secant_clean = (
        (~is_step0) & (cos_sy > jnp.maximum(jnp.sqrt(u), tau_glass)) & (tau_fp == 0.0)
        & ((tau_glass <= iso_var) | ((tau_glass < 0.5) & (cos_sy > 2.0 * tau_glass) & (g_snr > snr_thr)))
    )
    cubic_alpha = jnp.where(is_step0, 0.5, cubic_hermite_jax(f_p_safe, f_val, s_gp, s_gp + sy, u))
    (
        do_push, s_buf_n, y_buf_n, g_ss_n, g_sy_n, g_yy_n, valid_n, slots_n,
        count_n, gamma0_n, m_new, sl_new, gu_new, up_n, ug_n, ugp_n,
    ) = jax_push_gram(
        st, y, grad, s_sq, y_sq, sy, cos_sy, us_s, uy_s, us_y, uy_y,
        us_p, uy_p, us_g, uy_g, us_gp, uy_gp, is_step0, will_reject, grad_coh | secant_clean, tau_glass, u,
    )
    _, q_n, v_n = quad_qv_jax(gamma0_n, p_sq, up_n, m_new, gu_new, u)
    kappa = jnp.where(do_push & (k_old > u), rel_scale_jax(k_old, q_n, v_n, c_ref, u), 1.0)
    eta_n, ap_n = homeostasis_jax(
        is_step0, will_reject, do_push, eta0, st.eta, st.alpha_pre, x_n, g_n, s_sq, y_sq, sy,
        cos_sy, coh_ct, chi_pre, grad_coh, secant_clean, tau_noise, tau_glass, tau_fp, tau_nc, gamma0_n, count_n, u,
    )
    pi_3, p4_q_n, p4_m_n, p4_m2_n, p4_c_n = schmitt_p4_jax(
        st.p4_q, st.p4_mean, st.p4_m2, st.p4_cnt, chi_pre, tau_fr, is_step0, u
    )
    (
        step_out, s_new, p_new, x_sf_n, sf_c_n, eta_f, ap_f, f_ref_n, e_zh_n, res_n, q_zh_n, w_rcap_n, rb,
    ) = jax_pass2_update(
        x, grad, f_val, st.p, st.g_prev, st.s_prev, st.x_sf_avg, s_buf_n, y_buf_n, sl_new, m_new, gu_new,
        up_n, ug_n, ugp_n, p_sq, g_sq, p_g, s_sq, x_n, g_n, gamma0_n, eta_n, ap_n, count_n,
        lam_pre, cos_sy, coh_ct, tau_glass, tau_saddle, l_t, cubic_alpha, pi_3, w_k, grad_coh, kappa,
        f_ref, last_e, zh_q, wall_tg, wall_l, st.wall_r_cap, st.sf_count, is_step0, u,
    )
    return step_out.astype(in_dt), FusedJaxState(
        p_new, x_sf_n, jnp.where(rb, st.g_prev, grad), s_new, st.s_prev,
        n_new, nd_n, pl_n, ws_n, has_n_new, s_buf_n, y_buf_n, g_ss_n, g_sy_n, g_yy_n, valid_n,
        slots_n, count_n, gamma0_n, eta_f, ap_f, jnp.where(rb, st.f_prev, f_val),
        f_ref_n, e_zh_n, res_n, q_zh_n, wall_tg, wall_l, w_rcap_n, sf_c_n,
        p4_q_n, p4_m_n, p4_m2_n, p4_c_n, st.step + 1,
    )
