"""Pure-JAX FusedJaxState PyTree, max_rank validation, and Landau-cusp Schmitt P4 gate."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from gnco_1m.fused.jax_step_math import jnp


class FusedJaxState(NamedTuple):
    """Pure JAX PyTree state for 2-pass compact-Gram SignedSecant + Zhang-Hager + P4 step."""

    p: Any
    x_sf_avg: Any
    g_prev: Any
    s_prev: Any
    s_prev2: Any
    n_prev: Any
    net_disp: Any
    path_len: Any
    win_steps: Any
    has_n: Any
    s_buf: Any
    y_buf: Any
    g_ss: Any
    g_sy: Any
    g_yy: Any
    valid_mask: Any
    slots: Any
    count: Any
    gamma_0: Any
    eta: Any
    alpha_pre: Any
    f_prev: Any
    f_ref: Any
    last_energy: Any
    reservoir_b: Any
    zh_q: Any
    wall_tau_g: Any
    wall_l: Any
    wall_r_cap: Any
    sf_count: Any
    p4_q: Any
    p4_mean: Any
    p4_m2: Any
    p4_cnt: Any
    step: Any


def _jax_work_dtype(x: Any) -> Any:
    """Keeps optimizer state in float32 for BF16/FP16 or FP64 on TPU/METAL (zero precision loss)."""
    assert jnp is not None
    if x.dtype in (jnp.bfloat16, jnp.float16):
        return jnp.float32
    if x.dtype == jnp.float64:
        try:
            dev = getattr(x, "device", None)
            if callable(dev):
                dev = dev()
            plat = str(getattr(dev, "platform", "")).lower()
            if plat in ("tpu", "metal"):
                return jnp.float32
        except Exception:
            pass
    return x.dtype


def jax_init_state(x0: Any, max_rank: int = 6) -> FusedJaxState:
    """Initializes pure-device FusedJaxState with TPU/BF16-safe work dtype (1 <= max_rank <= 8)."""
    assert jnp is not None, "JAX is not installed"
    if not (1 <= max_rank <= 8):
        raise ValueError("max_rank must be in [1, 8] for exact degree-8 nilpotent inverse")
    x_raw = jnp.asarray(x0).ravel()
    dt, d = _jax_work_dtype(x_raw), x_raw.shape[0]
    x = x_raw.astype(dt)
    z, z0 = jnp.zeros((d,), dtype=dt), jnp.array(0.0, dtype=dt)
    zm, i0 = jnp.zeros((max_rank, max_rank), dtype=dt), jnp.array(0, dtype=jnp.int32)
    return FusedJaxState(
        z, x, z, z, z, z, z, z0, i0, jnp.array(False),
        jnp.zeros((max_rank, d), dtype=dt), jnp.zeros((max_rank, d), dtype=dt),
        zm, zm, zm, jnp.zeros((max_rank,), dtype=dt), jnp.arange(max_rank, dtype=jnp.int32), i0,
        jnp.array(1.0, dtype=dt), z0, jnp.array(1.0, dtype=dt),
        jnp.array(jnp.inf, dtype=dt), z0, z0, z0, jnp.array(1.0, dtype=dt),
        z0, z0, jnp.array(jnp.inf, dtype=dt), jnp.array(1, dtype=jnp.int32),
        jnp.array(-1.0, dtype=dt), z0, z0, i0, i0,
    )


def schmitt_p4_jax(
    p4_q: Any, p4_mean: Any, p4_m2: Any, p4_cnt: Any,
    chi_pre: Any, frenet: Any, is_step0: Any, u: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Exact pure-JAX Landau-cusp Schmitt gate for P4_chaos matching Rust PhaseSwitcher."""
    dt = p4_q.dtype
    y = jnp.where((frenet <= 0.0) & (chi_pre < -1.0), -(chi_pre + 1.0) * jnp.maximum(-frenet, u), -1.0)
    cnt_n = jnp.where(is_step0, p4_cnt, p4_cnt + 1)
    cf = jnp.maximum(cnt_n.astype(dt), 1.0)
    delta = y - p4_mean
    mean_n = jnp.where(is_step0, p4_mean, p4_mean + delta / cf)
    m2_n = jnp.where(is_step0, p4_m2, p4_m2 + delta * (y - mean_n))
    sig = jnp.where(cnt_n > 1, jnp.sqrt(jnp.maximum(m2_n / jnp.maximum(cf - 1.0, 1.0), 0.0)), 0.0)
    h = jnp.where(sig > u, y / jnp.maximum(sig, u), jnp.where(y > 0.0, 2.0, jnp.where(y < 0.0, -2.0, 0.0)))
    c = 0.3849001794597505 * h
    th = jnp.arccos(jnp.clip(h, -1.0, 1.0)) / 3.0
    sc = 2.0 / math.sqrt(3.0)
    rp, rn = sc * jnp.cos(th), sc * jnp.cos(th + math.tau / 3.0)
    q_in = jnp.where(jnp.abs(rp - p4_q) <= jnp.abs(rn - p4_q), rp, rn)
    disc = jnp.sqrt(jnp.maximum(0.25 * c * c - 1.0 / 27.0, 0.0))
    q_out = jnp.cbrt(0.5 * c + disc) + jnp.cbrt(0.5 * c - disc)
    q_n = jnp.where(is_step0, p4_q, jnp.where(jnp.abs(h) < 1.0, q_in, q_out))
    pi_3 = jnp.where(is_step0, jnp.array(0.0, dtype=dt), jnp.clip(0.5 * (q_n + 1.0), 0.0, 1.0))
    return pi_3, q_n, mean_n, m2_n, cnt_n
