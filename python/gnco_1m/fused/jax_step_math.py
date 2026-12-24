"""Pure JAX algebraic helpers: exact BNS M_t via Euler product, Frenet/W_K & homeostasis."""

from __future__ import annotations

import importlib.util
from typing import Any

HAS_JAX = importlib.util.find_spec("jax") is not None
jnp: Any = None
_HIGH_PREC: Any = None
if HAS_JAX:
    import jax
    import jax.numpy as _jnp
    jnp, _HIGH_PREC = _jnp, jax.lax.Precision.HIGHEST

__all__ = [
    "HAS_JAX", "compact_m_jax", "frenet_wk_jax", "gu_block_jax",
    "homeostasis_jax", "jnp", "quad_qv_jax", "rel_scale_jax",
]


def compact_m_jax(
    g_sy: Any, g_yy: Any, valid: Any, slots: Any, gamma_0: Any, u: Any
) -> tuple[Any, Any]:
    """Exact 2m x 2m Byrd-Nocedal-Schnabel M_t via nilpotent Euler product (Precision.HIGHEST)."""
    m, v_ord = g_sy.shape[0], valid[slots]
    sy_o, yy_o = g_sy[jnp.ix_(slots, slots)], g_yy[jnp.ix_(slots, slots)]
    eye, mask2 = jnp.eye(m, dtype=g_sy.dtype), v_ord[:, None] * v_ord[None, :]
    r_raw = jnp.triu(sy_o) * mask2 + jnp.diag(1.0 - v_ord)
    d_diag = jnp.maximum(jnp.diag(r_raw), u)
    inv_sd = 1.0 / jnp.sqrt(d_diag)
    r_hat = (inv_sd[:, None] * r_raw) * inv_sd[None, :]
    n_nil = jnp.triu(r_hat, k=1)
    n2 = jnp.matmul(n_nil, n_nil, precision=_HIGH_PREC)
    p1 = jnp.matmul(eye - n_nil, eye + n2, precision=_HIGH_PREC)
    n4 = jnp.matmul(n2, n2, precision=_HIGH_PREC)
    r_hat_inv = jnp.matmul(p1, eye + n4, precision=_HIGH_PREC)
    r_inv = ((inv_sd[:, None] * r_hat_inv) * inv_sd[None, :]) * mask2
    mid = jnp.diag(d_diag * v_ord) + gamma_0 * (yy_o * mask2)
    w1 = jnp.matmul(jnp.matmul(r_inv.T, mid, precision=_HIGH_PREC), r_inv, precision=_HIGH_PREC)
    top = jnp.concatenate([w1, -gamma_0 * r_inv.T], axis=1)
    bot = jnp.concatenate([-gamma_0 * r_inv, jnp.zeros((m, m), dtype=g_sy.dtype)], axis=1)
    return jnp.concatenate([top, bot], axis=0), slots


def rel_scale_jax(k_t: Any, q: Any, v: Any, c: Any, u: Any) -> Any:
    """Exact algebraic relativistic scaling factor beta in pure JAX."""
    ok = (k_t > 0.0) & (q > u)
    r = jnp.where(ok, k_t / jnp.maximum(q, u), 0.0)
    rad = 2.0 * r + r * r * (jnp.maximum(v, 0.0) / jnp.maximum(c * c, u * u))
    return jnp.where(ok & (rad > 0.0), jnp.sqrt(jnp.maximum(rad, 0.0)), 0.0)


def quad_qv_jax(gamma_0: Any, vec_sq: Any, u_vec: Any, m_mat: Any, g_u: Any, u: Any) -> tuple[Any, Any, Any]:
    """Returns (z = M u_vec, Q = <w, B w>, Cauchy-Schwarz-guarded V = ||B w||^2)."""
    z = m_mat @ u_vec
    uz = jnp.dot(u_vec, z)
    q = jnp.maximum(gamma_0 * vec_sq + uz, 0.0)
    v_raw = gamma_0 * gamma_0 * vec_sq + 2.0 * gamma_0 * uz + jnp.dot(z, g_u @ z)
    v = jnp.maximum(v_raw, jnp.where(vec_sq > u, (q * q) / jnp.maximum(vec_sq, u), 0.0))
    return z, q, v


def gu_block_jax(g_ss: Any, g_sy: Any, g_yy: Any, slots: Any) -> Any:
    """Extracts ordered 2m x 2m Gram block G_U = U^T U."""
    ss, sy, yy = g_ss[jnp.ix_(slots, slots)], g_sy[jnp.ix_(slots, slots)], g_yy[jnp.ix_(slots, slots)]
    return jnp.concatenate([jnp.concatenate([ss, sy], axis=1), jnp.concatenate([sy.T, yy], axis=1)], axis=0)


def frenet_wk_jax(
    s_prev: Any, s_prev2: Any, n_prev: Any, net_disp: Any, path_len: Any,
    win_steps: Any, has_n: Any, step: Any, u: Any,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Exact ChaosFilter Frenet tau & W_K matching Rust CoreEngine bit-for-bit."""
    sn = jnp.sqrt(jnp.maximum(jnp.dot(s_prev, s_prev), 0.0))
    s2n = jnp.sqrt(jnp.maximum(jnp.dot(s_prev2, s_prev2), 0.0))
    rst = win_steps >= 8
    nd_b = jnp.where(rst, jnp.zeros_like(net_disp), net_disp)
    pl_b = jnp.where(rst, jnp.array(0.0, dtype=s_prev.dtype), path_len)
    ws_b = jnp.where(rst, jnp.array(0, dtype=jnp.int32), win_steps)
    nd_n = jnp.where(step == 0, net_disp, nd_b + s_prev)
    pl_n = jnp.where(step == 0, path_len, pl_b + sn)
    ws_n = jnp.where(step == 0, win_steps, ws_b + 1)
    w_k = jnp.where(step == 0, 1.0, jnp.clip(jnp.linalg.norm(nd_n) / jnp.maximum(pl_n, u), 0.0, 1.0))
    tk, tp = s_prev / jnp.maximum(sn, u), s_prev2 / jnp.maximum(s2n, u)
    c = jnp.clip(jnp.dot(tp, tk), -1.0, 1.0)
    n_raw = c * tk - tp
    nn = jnp.linalg.norm(n_raw)
    small_n, nk = nn <= u * 64.0, n_raw / jnp.maximum(nn, u)
    a, b, d0 = jnp.dot(tk, n_prev), jnp.dot(tp, nk), jnp.dot(n_prev, nk)
    tau_full = jnp.where(1.0 + c <= u * 64.0, -1.0, jnp.clip(d0 - (a * b) / jnp.maximum(1.0 + c, u), -1.0, 1.0))
    tau = jnp.where(step < 2, 1.0, jnp.where(small_n, jnp.where(c >= 0.0, 1.0, -1.0), jnp.where(has_n, tau_full, 1.0)))
    upd_n = (step >= 2) & (~small_n)
    return tau, w_k, nd_n, pl_n, ws_n, jnp.where(upd_n, nk, n_prev), has_n | upd_n


def homeostasis_jax(
    is_step0: Any, will_reject: Any, pushed: Any, eta0: Any, eta_old: Any, ap_old: Any, x_n: Any, g_n: Any,
    s_sq: Any, y_sq: Any, sy: Any, cos_sy: Any, coh_ct: Any, chi_pre: Any,
    grad_coh: Any, secant_clean: Any, tau_noise: Any, tau_glass: Any, tau_fp: Any, tau_nc: Any,
    gamma0_n: Any, count_n: Any, u: Any,
) -> tuple[Any, Any]:
    """Anti-freeze BB1/BB2 + odd-symmetric asinh homeostasis with Reject-Before-Secant guard."""
    eta_sc = jnp.clip(jnp.maximum(x_n, 1.0) / jnp.maximum(g_n, u), jnp.sqrt(u), 1.0 / jnp.sqrt(u))
    eta_sf = jnp.maximum(jnp.where(is_step0, eta0, eta_old), u * eta_sc)
    eps_s = u * jnp.maximum(x_n * x_n, 1.0)
    lt = jnp.sqrt(jnp.maximum(y_sq / jnp.maximum(s_sq, u), 0.0))
    lam_abs = jnp.abs(sy) / jnp.maximum(s_sq, u)
    eta_bb = jnp.where(
        sy > u, (1.0 / jnp.maximum(lt, u)) * (jnp.maximum(cos_sy, jnp.sqrt(u)) ** (-coh_ct)), 1.0 / jnp.maximum(lt, u)
    )
    neg_b = jnp.where(sy <= 0.0, jnp.maximum(coh_ct, 0.0), 0.0)
    ln_sf = jnp.log(eta_sf)
    ln_norm = jnp.where(lt > u, ln_sf + jnp.arcsinh(jnp.log(jnp.maximum(eta_bb, u * eta_sc) / eta_sf)) + neg_b, ln_sf)
    ln_noise = ln_sf + jnp.arcsinh(jnp.log(jnp.maximum(1.0 / jnp.maximum(lam_abs, u), u * eta_sc) / eta_sf))
    ln_chaos = ln_sf - 0.5 * (1.0 - coh_ct) * jnp.log(1.0 - chi_pre)
    ln_mid = jnp.where(chi_pre < -1.0, ln_chaos, ln_norm)
    ln_n = jnp.where(
        (s_sq <= eps_s) & (g_n * g_n > u), ln_sf + jnp.arcsinh(jnp.log(eta_sc / eta_sf)),
        jnp.where((~grad_coh) & (~secant_clean) & (lam_abs > u), ln_noise, ln_mid),
    )
    eta_upd = jnp.clip(jnp.exp(ln_n), u * eta_sc, (1.0 / u) * eta_sc)
    eta_n = jnp.where(is_step0, eta0, jnp.where(will_reject, eta_old, eta_upd))
    ap_s = jnp.clip(ap_old, u, 1.0 / jnp.sqrt(u))
    t_max = jnp.maximum(jnp.maximum(tau_glass, tau_fp), tau_nc)
    exp_ap = jnp.where(secant_clean, tau_noise * jnp.cbrt(t_max), tau_noise)
    ap_raw = (jnp.maximum(eta_n, u) / jnp.maximum(gamma0_n, u)) ** exp_ap
    ap_tgt = jnp.where(count_n == 0, 1.0, jnp.maximum(ap_raw, 1.0))
    ap_ln = jnp.where(
        chi_pre < -1.0, jnp.log(ap_s) - 0.5 * (1.0 - coh_ct) * jnp.log(1.0 - chi_pre),
        jnp.log(ap_s) + jnp.arcsinh(jnp.log(ap_tgt / ap_s)),
    )
    ap_upd = jnp.where(pushed & secant_clean, ap_tgt, jnp.clip(jnp.exp(ap_ln), u, ap_tgt))
    return eta_n, jnp.where(is_step0, jnp.array(1.0, dtype=eta_n.dtype), jnp.where(will_reject, ap_old, ap_upd))
