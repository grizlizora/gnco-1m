"""Gap 3: Generalized G-SOD lift (EFS_gen > 1), exact Tropical l->inf ray, k-D Sobol WKB HJB."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, validate_vector


@dataclass(frozen=True)
class GSODResult:
    """Result of Generalized Simulated Lifting (G-SOD) with tropical l->inf renormalization."""

    x_escaped: FloatArray
    fun_escaped: float
    efs_gen: float
    escaped: bool


@dataclass(frozen=True)
class HJBResult:
    """Result of non-circular k-D Sobol WKB discounted HJB surrogate step."""

    x_next: FloatArray
    fun_next: float
    wkb_action: float
    improved: bool


def gsod_escape_discriminant(
    h_gn_vv: float, g_outer_vv: float, t3_vvv: float = 0.0, l4: float = 1.0
) -> float:
    """Universal escape discriminant EFS_gen = (-G[v,v] / H_GN[v,v]) + T3^2 / (3 H_GN L4)."""
    u = native.u_mach_for_bits(53)
    denom = max(h_gn_vv, u)
    return (-g_outer_vv / denom) + (t3_vvv * t3_vvv) / (3.0 * denom * max(l4, u))


def tropical_gsod_escape(
    eval_fn: Callable[[FloatArray], float],
    x_hat: FloatArray,
    v_hat: FloatArray,
    h_gn_v: FloatArray,
    g_outer_v: FloatArray,
    t3_vvv: float = 0.0,
    l4: float = 1.0,
    f0: float | None = None,
    max_scales: int = 5,
) -> GSODResult:
    """Exact tropical l->inf rays x_beta = s*v and x_gamma = -s/(2|mu_min(G)|) H_GN v.
    Supports dynamic scale count K = min(5, floor(rem/4)) with zero distorting renorm."""
    x0 = validate_vector(x_hat, name="x_hat")
    v = validate_vector(v_hat, expected_dim=x0.shape[0], name="v_hat")
    v = v / max(float(np.linalg.norm(v)), 1e-15)
    hgn = validate_vector(h_gn_v, expected_dim=x0.shape[0], name="h_gn_v")
    gout = validate_vector(g_outer_v, expected_dim=x0.shape[0], name="g_outer_v")

    h_gn_vv = float(native.pairwise_dot(v, hgn))
    g_outer_vv = float(native.pairwise_dot(v, gout))
    efs = gsod_escape_discriminant(h_gn_vv, g_outer_vv, t3_vvv, l4)
    f_base = float(f0) if f0 is not None else float(eval_fn(x0))
    if efs <= 1.0 or not math.isfinite(efs) or not math.isfinite(f_base):
        return GSODResult(x_escaped=x0, fun_escaped=f_base, efs_gen=efs, escaped=False)

    mu_abs = max(abs(g_outer_vv), native.u_mach_for_bits(53))
    ray_gamma = -(0.5 / mu_abs) * hgn
    combo_norm = max(float(np.linalg.norm(v + ray_gamma)), float(np.linalg.norm(-v + ray_gamma)), 1.0)
    base_scale = max(float(np.linalg.norm(x0)), 1.0)
    k_scales = max(1, min(5, max_scales))
    scales = (-1, 0, -2, 1, -3)[:k_scales]
    best_x, best_f = x0, f_base
    for s_pow in scales:
        s_b = (2.0**s_pow) * base_scale
        s_c = min(s_b, 2.0 * base_scale / combo_norm)
        for cand in (x0 + s_b * v, x0 - s_b * v, x0 + s_c * (v + ray_gamma), x0 + s_c * (-v + ray_gamma)):
            if np.all(np.isfinite(cand)):
                fc = float(eval_fn(cand))
                if math.isfinite(fc) and fc < best_f:
                    best_x, best_f = cand, fc
    return GSODResult(x_escaped=best_x, fun_escaped=best_f, efs_gen=efs, escaped=best_f < f_base)


def sobol_wkb_hjb_step(
    eval_fn: Callable[[FloatArray], float],
    x_center: FloatArray,
    basis_q: list[FloatArray],
    lam_disc: float = 0.5,
    radius: float | None = None,
    n_quad_pow2: int = 4,
    f0: float | None = None,
) -> HJBResult:
    """Non-circular k-D Sobol WKB discounted HJB surrogate in range(Q_t): zero NN training."""
    x0 = validate_vector(x_center, name="x_center")
    f_base = float(f0) if f0 is not None else float(eval_fn(x0))
    if not basis_q or not math.isfinite(f_base):
        return HJBResult(x_next=x0, fun_next=f_base, wkb_action=f_base, improved=False)

    k = len(basis_q)
    q_mat = np.stack([validate_vector(q, expected_dim=x0.shape[0]) for q in basis_q], axis=1)
    r = radius if radius is not None else max(1.0, float(np.linalg.norm(x0)))
    pts = (2.0 * qmc.Sobol(d=k, scramble=False).random_base2(m=max(2, min(n_quad_pow2, 6))) - 1.0) * r

    lam = max(lam_disc, native.u_mach_for_bits(53))
    cands, actions, f_vals = [x0], [f_base], [f_base]
    for z_coord in pts:
        cand = np.ascontiguousarray(x0 + q_mat @ z_coord, dtype=np.float64)
        if not bool(np.all(np.isfinite(cand))):
            continue
        fy = float(eval_fn(cand))
        if math.isfinite(fy):
            cands.append(cand)
            actions.append(fy + math.sqrt(2.0 * lam) * float(np.linalg.norm(z_coord)))
            f_vals.append(fy)

    min_act = min(actions)
    beta = 1.0 / max(max(actions) - min_act, native.u_mach_for_bits(53))
    weights = np.array([math.exp(-beta * (a - min_act)) for a in actions], dtype=np.float64)
    w_sum = float(np.sum(weights))
    weights = weights / w_sum if (math.isfinite(w_sum) and w_sum > 0.0) else np.full(len(cands), 1.0 / len(cands))
    bary = sum((float(w) * c for w, c in zip(weights, cands, strict=True)), np.zeros_like(x0))
    f_bary = float(eval_fn(bary)) if bool(np.all(np.isfinite(bary))) else float("inf")
    best_idx = int(np.argmin(f_vals))
    use_bary = math.isfinite(f_bary) and f_bary <= f_vals[best_idx]
    best_x, best_f = (bary, f_bary) if use_bary else (cands[best_idx], f_vals[best_idx])
    return HJBResult(x_next=best_x, fun_next=best_f, wkb_action=min_act, improved=best_f < f_base)
