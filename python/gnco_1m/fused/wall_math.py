"""shared O(1) WallState & 0-eval Cubic Hermite math for PyTorch/Triton & pure JAX."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.jax_step_math import jnp


def cubic_hermite_f(f0: float, f1: float, g0: float, g1: float, u: float) -> float:
    """0-eval exact Cubic Hermite minimizer on [0, 1] matching Rust energy_math::cubic_hermite_alpha."""
    lo, hi = math.sqrt(u), 1.0 - math.sqrt(u)
    quad_fb = max(lo, min(hi, -g0 / (g1 - g0))) if (g1 > g0 + u and g0 < 0.0) else 0.5
    if not (math.isfinite(f0) and math.isfinite(f1) and math.isfinite(g0) and math.isfinite(g1)):
        return quad_fb
    d1 = g0 + g1 - 3.0 * (f1 - f0)
    disc = d1 * d1 - g0 * g1
    if not math.isfinite(disc) or disc < 0.0:
        return quad_fb
    d2 = math.sqrt(disc)
    denom = g1 - g0 + 2.0 * d2
    if not math.isfinite(denom) or abs(denom) <= u:
        return quad_fb
    alpha = 1.0 - (g1 + d2 - d1) / denom
    return max(lo, min(hi, alpha)) if math.isfinite(alpha) else quad_fb


def wall_observe_f(tau_g_ema: float, l_ema: float, tau_glass: float, l_t: float, accepted: bool) -> tuple[float, float]:
    """Updates O(1) WallState EMA matching Rust WallState::observe."""
    tg = 0.5 * tau_g_ema + 0.5 * max(0.0, min(1.0, tau_glass))
    ok_l = accepted and math.isfinite(l_t) and l_t > 0.0
    le = (l_t if l_ema <= 0.0 else 0.5 * l_ema + 0.5 * l_t) if ok_l else l_ema
    return tg, le


def wall_eff_radius_f(
    tau_g_ema: float, l_ema: float, r_cap: float, r_glob: float, s_norm: float, g_n: float, l_t: float, u: float
) -> float:
    """Effective relativistic radius min(r_glob, R_anh, r_cap) matching Rust WallState::effective_radius."""
    r_eff = min(r_glob, r_cap)
    if tau_g_ema > u:
        l_ref = max(l_t, l_ema, u)
        l_ratio = max(l_t / l_ema, 1.0) if l_ema > u else 1.0
        r_num = max(s_norm, g_n / l_ref, u)
        r_anh = r_num / (tau_g_ema * math.sqrt(l_ratio))
        if math.isfinite(r_anh) and r_anh > u:
            r_eff = min(r_eff, r_anh)
    return max(r_eff, u)


def wall_on_accept_f(r_cap: float, r_glob: float) -> float:
    """Doubles finite r_cap on accepted step, releasing to inf above r_glob."""
    if math.isfinite(r_cap):
        nxt = r_cap * 2.0
        return float("inf") if nxt > r_glob else nxt
    return r_cap


def cubic_hermite_jax(f0: Any, f1: Any, g0: Any, g1: Any, u: Any) -> Any:
    """Branchless pure-JAX 0-eval Cubic Hermite minimizer on [0, 1]."""
    lo, hi = jnp.sqrt(u), 1.0 - jnp.sqrt(u)
    quad_fb = jnp.where((g1 > g0 + u) & (g0 < 0.0), jnp.clip(-g0 / jnp.maximum(g1 - g0, u), lo, hi), 0.5)
    fin = jnp.isfinite(f0) & jnp.isfinite(f1) & jnp.isfinite(g0) & jnp.isfinite(g1)
    d1 = g0 + g1 - 3.0 * (f1 - f0)
    disc = d1 * d1 - g0 * g1
    ok_d = fin & jnp.isfinite(disc) & (disc >= 0.0)
    d2 = jnp.sqrt(jnp.maximum(disc, 0.0))
    denom = g1 - g0 + 2.0 * d2
    ok_den = ok_d & jnp.isfinite(denom) & (jnp.abs(denom) > u)
    alpha = 1.0 - (g1 + d2 - d1) / jnp.where(ok_den, denom, 1.0)
    return jnp.where(ok_den & jnp.isfinite(alpha), jnp.clip(alpha, lo, hi), quad_fb)


def wall_observe_jax(
    tau_g_ema: Any, l_ema: Any, tau_glass: Any, l_t: Any, accepted: Any, is_step0: Any
) -> tuple[Any, Any]:
    """Branchless pure-JAX WallState::observe."""
    tg = jnp.where(is_step0, tau_g_ema, 0.5 * tau_g_ema + 0.5 * jnp.clip(tau_glass, 0.0, 1.0))
    upd_l = (~is_step0) & accepted & jnp.isfinite(l_t) & (l_t > 0.0)
    le = jnp.where(upd_l, jnp.where(l_ema <= 0.0, l_t, 0.5 * l_ema + 0.5 * l_t), l_ema)
    return tg, le


def wall_eff_radius_jax(
    tau_g_ema: Any, l_ema: Any, r_cap: Any, r_glob: Any, s_norm: Any, g_n: Any, l_t: Any, u: Any
) -> Any:
    """Branchless pure-JAX WallState::effective_radius."""
    r_eff = jnp.minimum(r_glob, r_cap)
    l_ref = jnp.maximum(jnp.maximum(l_t, l_ema), u)
    l_ratio = jnp.where(l_ema > u, jnp.maximum(l_t / jnp.maximum(l_ema, u), 1.0), 1.0)
    r_num = jnp.maximum(jnp.maximum(s_norm, g_n / l_ref), u)
    r_anh = r_num / jnp.maximum(tau_g_ema * jnp.sqrt(l_ratio), u)
    use_anh = (tau_g_ema > u) & jnp.isfinite(r_anh) & (r_anh > u)
    return jnp.maximum(jnp.where(use_anh, jnp.minimum(r_eff, r_anh), r_eff), u)


def wall_on_accept_jax(r_cap: Any, r_glob: Any) -> Any:
    """Branchless pure-JAX WallState::on_accept."""
    nxt = r_cap * 2.0
    return jnp.where(jnp.isfinite(r_cap), jnp.where(nxt > r_glob, jnp.inf, nxt), r_cap)
