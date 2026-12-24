"""Pure JAX Pass-2 fused Zhang-Hager update, Gram-diversity eviction & dual-regime rollback."""

from __future__ import annotations

from typing import Any

from gnco_1m.fused.jax_step_math import compact_m_jax, gu_block_jax, jnp, quad_qv_jax, rel_scale_jax
from gnco_1m.fused.wall_math import wall_eff_radius_jax, wall_on_accept_jax


def jax_push_gram(
    st: Any, y: Any, grad: Any, s_sq: Any, y_sq: Any, sy: Any, cos_sy: Any,
    us_s: Any, uy_s: Any, us_y: Any, uy_y: Any, us_p: Any, uy_p: Any,
    us_g: Any, uy_g: Any, us_gp: Any, uy_gp: Any, is_step0: Any, will_reject: Any,
    can_push: Any, tau_glass: Any, u: Any,
) -> tuple[Any, ...]:
    """Branchless pure-JAX SignedSecant rank-1 Gram-diversity eviction & Zhou-Gao-Dai ABB."""
    m, u2 = st.s_buf.shape[0], u * u
    tau_c = jnp.clip(tau_glass, 0.0, 1.0)
    pos_ch, neg_ch, lam_s = cos_sy > jnp.sqrt(u), (-cos_sy) > (u**0.25), sy / jnp.maximum(s_sq, u2)
    a_y = jnp.where(pos_ch, 1.0, cos_sy * cos_sy)
    a_s = jnp.where(pos_ch, 0.0, (1.0 - cos_sy * cos_sy) * jnp.abs(lam_s) - 2.0 * cos_sy * cos_sy * lam_s)
    sig_t = jnp.where(pos_ch, sy, jnp.abs(sy))
    yt_sq = a_s * a_s * s_sq + 2.0 * a_s * a_y * sy + a_y * a_y * y_sq
    ok_curv = (
        (s_sq > u2) & (y_sq > u2) & (yt_sq > u2) & (jnp.abs(cos_sy) > tau_c)
        & (sig_t > u * jnp.sqrt(jnp.maximum(s_sq * yt_sq, 0.0)))
    )
    do_push = (~is_step0) & (~will_reject) & can_push & (pos_ch | neg_ch) & ok_curv
    is_full = st.count >= m
    ord_ss = jnp.diag(st.g_ss)[st.slots]
    col = jnp.abs(us_s[st.slots]) / (jnp.sqrt(jnp.maximum(ord_ss, 0.0)) * jnp.sqrt(jnp.maximum(s_sq, 0.0)) + u)
    col_masked = jnp.where(jnp.arange(m, dtype=jnp.int32) < (m - 1), col, -1.0)
    evict_pos = jnp.where((tau_c <= jnp.sqrt(u)) & (m > 1), jnp.argmax(col_masked).astype(jnp.int32), jnp.int32(0))
    sl = jnp.where(is_full, st.slots[evict_pos], st.count)
    idx_ar = jnp.arange(m, dtype=jnp.int32)
    nxt_sl = st.slots[jnp.minimum(idx_ar + 1, m - 1)]
    shifted = jnp.where(idx_ar < evict_pos, st.slots, jnp.where(idx_ar < m - 1, nxt_sl, sl))
    slots_n = jnp.where(do_push & is_full, shifted, st.slots)
    s_buf_n = jnp.where(do_push, st.s_buf.at[sl].set(st.s_prev), st.s_buf)
    y_buf_n = jnp.where(do_push, st.y_buf.at[sl].set(a_s * st.s_prev + a_y * y), st.y_buf)
    ss_c, sy_c = us_s.at[sl].set(s_sq), (a_s * us_s + a_y * us_y).at[sl].set(sig_t)
    ys_c, yy_c = uy_s.at[sl].set(sig_t), (a_s * uy_s + a_y * uy_y).at[sl].set(yt_sq)
    g_ss_n = jnp.where(do_push, st.g_ss.at[:, sl].set(ss_c).at[sl, :].set(ss_c), st.g_ss)
    g_sy_n = jnp.where(do_push, st.g_sy.at[:, sl].set(sy_c).at[sl, :].set(ys_c), st.g_sy)
    g_yy_n = jnp.where(do_push, st.g_yy.at[:, sl].set(yy_c).at[sl, :].set(yy_c), st.g_yy)
    valid_n = jnp.where(do_push, st.valid_mask.at[sl].set(1.0), st.valid_mask)
    count_n = jnp.where(do_push, jnp.minimum(st.count + 1, m), st.count)
    g_bb1, g_bb2 = jnp.maximum(s_sq / jnp.maximum(sig_t, u2), u), jnp.maximum(sig_t / jnp.maximum(yt_sq, u2), u)
    w_c = 0.5 * cos_sy * cos_sy * (1.0 - tau_c)
    g_blend = jnp.maximum(jnp.exp(w_c * jnp.log(g_bb1) + (1.0 - w_c) * jnp.log(g_bb2)), u)
    g_abb = jnp.where(tau_c <= jnp.sqrt(u), jnp.where(cos_sy * cos_sy >= 0.5, g_bb1, g_bb2), g_blend)
    gamma0_n = jnp.where(do_push, g_abb, st.gamma_0)
    m_new, sl_new = compact_m_jax(g_sy_n, g_yy_n, valid_n, slots_n, gamma0_n, u)
    gu_new = gu_block_jax(g_ss_n, g_sy_n, g_yy_n, sl_new)
    def _upd_u(us: Any, uy: Any, v: Any) -> Any:
        sv, yv = jnp.dot(st.s_prev, v), jnp.dot(y, v)
        us_n = jnp.where(do_push, us.at[sl].set(sv), us)
        uy_n = jnp.where(do_push, uy.at[sl].set(a_s * sv + a_y * yv), uy)
        return jnp.concatenate([us_n[sl_new], uy_n[sl_new]])
    up_n, ug_n, ugp_n = _upd_u(us_p, uy_p, st.p), _upd_u(us_g, uy_g, grad), _upd_u(us_gp, uy_gp, st.g_prev)
    return (
        do_push, s_buf_n, y_buf_n, g_ss_n, g_sy_n, g_yy_n, valid_n, slots_n,
        count_n, gamma0_n, m_new, sl_new, gu_new, up_n, ug_n, ugp_n,
    )


def jax_pass2_update(
    x: Any, grad: Any, f_val: Any, p: Any, g_prev: Any, s_prev: Any, x_sf_avg: Any,
    s_buf_n: Any, y_buf_n: Any, sl_new: Any, m_new: Any, gu_new: Any,
    up_n: Any, ug_n: Any, ugp_n: Any, p_sq: Any, g_sq: Any, p_g: Any, s_sq: Any,
    x_n: Any, g_n: Any, gamma0_n: Any, eta_n: Any, ap_n: Any, count_n: Any,
    lam_pre: Any, cos_sy: Any, coh_ct: Any, tau_glass: Any, tau_saddle: Any, l_t: Any,
    cubic_alpha: Any, pi_3: Any, w_k: Any, grad_coh: Any, kappa: Any,
    f_ref: Any, last_e: Any, zh_q: Any, wall_tg: Any, wall_l: Any, wall_rcap: Any,
    sf_cnt: Any, is_step0: Any, u: Any,
) -> tuple[Any, ...]:
    """Pass-2 conformal step, WallState c_speed, Raydan/ZH ledger & dual-regime rollback."""
    dt, d, m = x.dtype, x.shape[0], s_buf_n.shape[0]
    eta_noise = jnp.maximum(jnp.sqrt(eta_n * jnp.maximum(x_n, 1.0) / jnp.maximum(g_n, u)), eta_n)
    eta_eff = jnp.where(count_n == 0, jnp.where((~grad_coh) & (g_n > u), eta_noise, eta_n), ap_n)
    dt_s = jnp.sqrt(jnp.maximum(eta_eff, u))
    r_glob, s_norm = jnp.maximum(x_n, 1.0) * 2.0, jnp.where(is_step0, 0.0, jnp.sqrt(jnp.maximum(s_sq, 0.0)))
    is_stoch = (count_n == 0) & (~grad_coh)
    r_eff = jnp.where(is_stoch, r_glob, wall_eff_radius_jax(wall_tg, wall_l, wall_rcap, r_glob, s_norm, g_n, l_t, u))
    c_spd = r_eff / jnp.maximum(dt_s, u)
    m_eff = jnp.maximum(jnp.ceil(jnp.log2(jnp.array(float(d + 2), dtype=dt))), 2.0)
    smooth_kick = (count_n > 0) & (tau_saddle == 0.0) & (wall_tg < (0.5 / m_eff))
    damp_arg = ((1.0 - tau_saddle) + 0.5 * (1.0 - coh_ct) + 0.25 * pi_3) * jnp.sqrt(jnp.maximum(lam_pre, 0.0)) * dt_s
    hd = jnp.where(is_step0 | smooth_kick, jnp.array(1.0, dtype=dt), jnp.exp(-damp_arg))
    cp, cg = jnp.where(smooth_kick, jnp.array(0.0, dtype=dt), hd * kappa), -dt_s
    pm_sq = cp * cp * p_sq + 2.0 * cp * cg * p_g + cg * cg * g_sq
    z_m, q_m, v_m = quad_qv_jax(gamma0_n, pm_sq, cp * up_n + cg * ug_n, m_new, gu_new, u)
    gam_m = jnp.sqrt(1.0 + v_m / jnp.maximum(c_spd * c_spd, u * u))
    q_e, v_e = q_m * hd * hd, v_m * hd * hd
    k_e = q_e / (jnp.sqrt(1.0 + v_e / jnp.maximum(c_spd * c_spd, u * u)) + 1.0)
    f_fin = jnp.isfinite(f_val)
    f_safe = jnp.where(f_fin, f_val, f_ref)
    f_ref_n, last_e_s = jnp.minimum(f_ref, f_safe), last_e + jnp.maximum(f_ref - f_safe, 0.0)
    u_pot = jnp.where(f_fin, jnp.maximum(f_safe - f_ref_n, 0.0), jnp.array(jnp.inf, dtype=dt))
    gam_zh = jnp.where(tau_glass <= u, 1.0 - 1.0 / m_eff, (1.0 - 1.0 / m_eff) * (1.0 - 0.5 * (1.0 + cos_sy) * w_k))
    c1 = f_fin & ((u_pot + k_e) <= last_e_s)
    c2, c3 = f_fin & (~c1) & (u_pot <= last_e_s), (~c1) & (~(f_fin & (u_pot <= last_e_s)))
    q_zh_n = jnp.where(c1, gam_zh * zh_q + 1.0, zh_q)
    e_zh_n = jnp.where(c1, (gam_zh * zh_q * last_e_s + u_pot + k_e) / q_zh_n, last_e_s)
    res_n = jnp.where(c1, jnp.maximum(e_zh_n - (u_pot + k_e), 0.0), 0.0)
    k_allow = jnp.maximum(last_e_s - u_pot, 0.0)
    beta_sh = jnp.where(c2, jnp.clip(rel_scale_jax(k_allow, q_e, v_e, c_spd, u), 0.0, 1.0), 1.0)
    om_raw = jnp.maximum((u_pot - last_e_s) / jnp.maximum(last_e_s, u), 0.0)
    omega = jnp.where(c3 & f_fin, om_raw, jnp.where(c3, 1.0, 0.0))
    brake = jnp.where(is_stoch, 1.0 / (1.0 + omega), 1.0 / (1.0 + jnp.log1p(omega)))
    is_wall = (tau_glass >= 0.5) | ((tau_glass > jnp.sqrt(u)) & (omega > 1.0))
    eta_f = jnp.where(c3, eta_n * brake, eta_n)
    ap_f = jnp.where(c3 & (is_wall | is_stoch), jnp.maximum(ap_n * brake, u), ap_n)
    p_mid = cp * p + cg * grad
    u_comb = (z_m[:m] @ s_buf_n[sl_new]) + (z_m[m:] @ y_buf_n[sl_new])
    step_acc = (dt_s / gam_m) * (gamma0_n * p_mid + u_comb)
    z_gp = m_new @ ugp_n
    bg_prev = gamma0_n * g_prev + (z_gp[:m] @ s_buf_n[sl_new]) + (z_gp[m:] @ y_buf_n[sl_new])
    bt_eta = jnp.where(count_n == 0, eta_f, ap_f)
    s_lim = jnp.where(is_stoch, jnp.maximum(0.5 * s_norm, u), jnp.maximum(jnp.minimum(brake, 0.5) * s_norm, u))
    bt_sc = bt_eta * jnp.minimum(s_lim / jnp.maximum(bt_eta * jnp.linalg.norm(bg_prev), u), 1.0)
    rollback = c3 & (~is_step0)
    use_cubic = rollback & (~is_stoch) & (~is_wall)
    step_rb = jnp.where(use_cubic, cubic_alpha * s_prev, -bt_sc * bg_prev)
    step_out = jnp.where(rollback, step_rb - s_prev, jnp.where(c3, step_acc * brake, step_acc))
    s_new = jnp.where(rollback, step_rb, step_out)
    p_new = jnp.where(c3, jnp.zeros_like(p), (hd * beta_sh) * p_mid)
    rc_rej = jnp.where(rollback & (~is_stoch) & is_wall, s_lim, wall_rcap)
    wall_rcap_n = jnp.where(c3, rc_rej, wall_on_accept_jax(wall_rcap, r_glob))
    upd_sf = (~rollback) & (~is_step0)
    sf_cnt_n = jnp.where(upd_sf, sf_cnt + 1, sf_cnt)
    x_sf_n = jnp.where(upd_sf, x_sf_avg + (x - x_sf_avg) / sf_cnt_n.astype(dt), x_sf_avg)
    return step_out, s_new, p_new, x_sf_n, sf_cnt_n, eta_f, ap_f, f_ref_n, e_zh_n, res_n, q_zh_n, wall_rcap_n, rollback
