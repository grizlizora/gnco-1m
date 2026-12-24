"""Pure-JAX jit-safe 2D tau_mat & Degree-3 Remez Polar-Express spectral blending (zero host sync)."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.jax_step_math import HAS_JAX, jnp, rel_scale_jax

__all__ = ["apply_2d_spectral_blend_jax", "polar_express_remez3_jax", "tau_mat_jax"]


def mat2d_shape(shape: tuple[int, ...]) -> tuple[int, int] | None:
    """Returns (r, c) for ndim >= 2 with min(r, c) >= 2, else None (1D flat zero-overhead skip)."""
    if len(shape) < 2:
        return None
    r, c = int(shape[0]), 1
    for s in shape[1:]:
        c *= int(s)
    return (r, c) if (r >= 2 and c >= 2) else None


def tau_mat_jax(mat_2d: Any, u: Any) -> Any:
    """Pure-JAX jit-safe 2D matrix structure detector tau_mat (zero host callbacks)."""
    assert jnp is not None
    import jax

    prec = jax.lax.Precision.HIGHEST
    r, c = mat_2d.shape
    m = mat_2d if r <= c else mat_2d.T
    p = m.shape[0]
    max_abs = jnp.max(jnp.abs(m))
    fin_ok = jnp.isfinite(max_abs) & (max_abs > u)
    ms = jnp.where(fin_ok, m, 0.0) / jnp.where(fin_ok, max_abs, 1.0)
    a0 = jnp.matmul(ms, ms.T, precision=prec)
    diag = jnp.diag(a0)
    tr_a, tr_a2, diag_sq = jnp.sum(diag), jnp.sum(a0 * a0), jnp.sum(diag * diag)
    ok = fin_ok & (tr_a > u) & (tr_a2 > u)
    pf = jnp.array(float(p), dtype=m.dtype)
    phi_r = jnp.clip((pf / (pf - 1.0)) * (1.0 - tr_a2 / jnp.maximum(tr_a * tr_a, u)), 0.0, 1.0)
    phi_a = jnp.sqrt(jnp.maximum(0.0, 1.0 - (tr_a * tr_a) / jnp.maximum(pf * tr_a2, u)))
    phi_c = jnp.sqrt(jnp.maximum(0.0, 1.0 - diag_sq / jnp.maximum(tr_a2, u)))
    return jnp.where(ok, jnp.clip(jnp.cbrt(phi_r * phi_a * phi_c), 0.0, 1.0), 0.0)


def polar_express_remez3_jax(mat_2d: Any, u: Any, tau_noise: float = 0.0) -> tuple[Any, Any]:
    """Pure-JAX jit-safe Degree-3 Remez Polar-Express with analytical k_max & lax.cond early skip."""
    assert HAS_JAX and jnp is not None
    import jax

    prec = jax.lax.Precision.HIGHEST
    r, c = mat_2d.shape
    tr = r > c
    m = mat_2d.T if tr else mat_2d
    p, dt = m.shape[0], m.dtype
    u_val = float(jnp.finfo(dt).eps)
    tn_f = max(0.0, min(1.0, float(tau_noise)))
    l0_floor = min(max(math.sqrt(u_val), tn_f / math.sqrt(float(p))), 1.0 - u_val)
    k_max = max(1, math.ceil(math.log2(1.0 / l0_floor)) + math.ceil(math.log2(-math.log2(u_val))))
    max_abs = jnp.max(jnp.abs(m))
    fin_ok = jnp.isfinite(max_abs) & (max_abs > u)
    safe_sc = jnp.where(fin_ok, max_abs, 1.0)
    ms = jnp.where(fin_ok, m, 0.0) / safe_sc
    a0 = jnp.matmul(ms, ms.T, precision=prec)
    tr_a, tr_a2 = jnp.sum(jnp.diag(a0)), jnp.sum(a0 * a0)
    sig_bar = jnp.maximum(jnp.minimum(jnp.sqrt(jnp.maximum(tr_a, u)), tr_a2**0.25), u)
    l0 = jnp.minimum(jnp.maximum(jnp.sqrt(u), tn_f / jnp.sqrt(jnp.array(float(p), dtype=dt))), 1.0 - u)
    eps_pol = jnp.maximum(jnp.sqrt(u), 0.5 * tn_f)
    eye = jnp.eye(p, dtype=dt)
    x0, r0 = ms / sig_bar, l0 * eye

    def _step(carry: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
        xk, rk, lk, uk = carry
        yk = jnp.matmul(xk, xk.T, precision=prec) + jnp.matmul(rk, rk.T, precision=prec)
        s2 = lk * lk + lk * uk + uk * uk
        xs = jnp.sqrt(s2 / 3.0)
        dk = (2.0 / 3.0) * xs + (lk * uk * (lk + uk)) / jnp.maximum(s2, u)
        ak, bk = 2.0 / jnp.maximum(dk, u), -2.0 / jnp.maximum(dk * s2, u)
        ck = ak * eye + bk * yk
        return (
            jnp.matmul(ck, xk, precision=prec), jnp.matmul(ck, rk, precision=prec),
            ak * lk + bk * (lk**3), ak * xs + bk * (xs**3),
        )

    def _body(_i: Any, carry: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
        xk, rk, lk, uk = carry
        yk = jnp.matmul(xk, xk.T, precision=prec) + jnp.matmul(rk, rk.T, precision=prec)
        eta_k = jnp.sqrt(jnp.sum((yk - eye) ** 2) / float(p))
        done = (eta_k <= eps_pol) | ((uk - lk) <= u)
        out: tuple[Any, Any, Any, Any] = jax.lax.cond(done, lambda c: c, _step, carry)
        return out

    xf, rf, _, _ = jax.lax.fori_loop(0, k_max, _body, (x0, r0, l0, jnp.sqrt(1.0 + l0 * l0)))
    m_sc = 0.5 * (rf + rf.T) / jnp.maximum(l0 * sig_bar, u)
    q_out = jnp.where(fin_ok, xf.T if tr else xf, 0.0)
    return q_out, jnp.where(fin_ok, m_sc / safe_sc, 0.0)


def apply_2d_spectral_blend_jax(
    step_flat: Any, p_ref_flat: Any, shape: tuple[int, ...], gamma_0: Any,
    x_n: Any, eta_used: Any, u: Any, tau_noise: float = 0.0,
) -> Any:
    """Pure-JAX jit-safe 2D Remez-3 spectral blend matching spectral_device.py (zero host sync)."""
    assert jnp is not None
    dims = mat2d_shape(shape)
    if dims is None:
        return step_flat
    r, c = dims
    p_ref = p_ref_flat.reshape(r, c)
    tau_m = tau_mat_jax(p_ref, u)
    qb, m_op = polar_express_remez3_jax(p_ref, u, tau_noise)
    p_s, q_s = float(min(r, c)), float(max(r, c))
    _ = gamma_0
    alpha_b = math.sqrt(p_s / q_s) * (
        jnp.sum(p_ref * p_ref) / (jnp.maximum(jnp.sum(p_ref * qb), 0.0) + u)
    )
    step_2d = step_flat.reshape(r, c)
    sp = (m_op @ step_2d.T).T if r > c else (m_op @ step_2d)
    s_hyb = ((1.0 - 0.5 * tau_m) * step_2d + (0.5 * tau_m * alpha_b) * sp).reshape(-1)
    q_o, v_o = jnp.maximum(jnp.dot(p_ref_flat, step_flat), 0.0), jnp.dot(step_flat, step_flat)
    q_n, v_n = jnp.maximum(jnp.dot(p_ref_flat, s_hyb), 0.0), jnp.dot(s_hyb, s_hyb)
    c_ref = (jnp.maximum(x_n, 1.0) * 2.0) / jnp.sqrt(jnp.maximum(eta_used, u))
    k_o = q_o / (jnp.sqrt(1.0 + v_o / jnp.maximum(c_ref * c_ref, u * u)) + 1.0)
    kap_norm = jnp.minimum(1.0, jnp.sqrt(v_o / jnp.maximum(v_n, u)))
    kap = jnp.where((tau_m > u) & (k_o > u) & (q_n > u), rel_scale_jax(k_o, q_n, v_n, c_ref, u), kap_norm)
    return jnp.where(tau_m > u, kap * s_hyb, step_flat)
