"""Deflated cubic-tensor power iteration + 3-eval exact 1D quartic tunneling."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.anharmonic_jet import AnharmonicJet
from gnco_1m.contracts import FloatArray
from gnco_1m.mountain_pass import citardauq_barrier_predictor


def _deflate_unit(w: FloatArray, dirs: list[FloatArray], u: float) -> FloatArray | None:
    """Projects w orthogonal to already-crossed mountain-pass unit directions and normalizes."""
    v = np.asarray(w, dtype=np.float64).copy()
    if not bool(np.all(np.isfinite(v))):
        return None
    for q in dirs:
        if not bool(np.all(np.isfinite(q))):
            return None
        v = v - float(native.pairwise_dot(q, v)) * q
    nrm = float(np.linalg.norm(v))
    return np.ascontiguousarray(v / nrm, dtype=np.float64) if (nrm > u and math.isfinite(nrm)) else None


def _record_deflate(dirs: list[FloatArray], v: FloatArray, dim: int, u: float) -> None:
    """Stores up to min(max(d - 1, 1), 12) orthonormal deflated mountain-pass directions."""
    if len(dirs) < min(max(dim - 1, 1), 12):
        u_v = _deflate_unit(v, dirs, u)
        if u_v is not None:
            dirs.append(u_v)


def tunnel_mountain_pass(
    metered_eval: Callable[[FloatArray], float],
    metered_grad: Callable[[FloatArray], FloatArray],
    jet: AnharmonicJet,
    x0: FloatArray,
    f0: float,
    g0: FloatArray,
    deflate_dirs: list[FloatArray],
    rem_fn: Callable[[], int],
    mantissa_bits: int = 53,
) -> tuple[FloatArray, float, FloatArray, bool]:
    """Deflated cubic-tensor power iteration (0-2 steps) + 3-eval 1D quartic line-jet & well jump."""
    u, s_x, best_x, best_f = native.u_mach_for_bits(mantissa_bits), max(1.0, float(np.linalg.norm(x0))), x0, f0
    if jet.t3_vec is not None and float(np.linalg.norm(jet.t3_vec)) > u:
        v_seed: FloatArray = -jet.t3_vec
    else:
        v_seed = jet.g_complex_dir if (jet.cr_valid and jet.g_complex_dir is not None) else jet.v_unit
    v_fun = _deflate_unit(v_seed, deflate_dirs, u)
    if v_fun is None:
        v_fun = _deflate_unit(jet.v_unit, deflate_dirs, u)
    if v_fun is None:
        v_fun = np.ascontiguousarray(jet.v_unit, dtype=np.float64)

    # Deflated cubic-tensor power iteration (0-2 steps): aligns with hidden nonlinear funnel axis
    h_g = (u**0.25) * s_x
    for _ in range(2):
        if rem_fn() < 6:
            break
        gp, gm = metered_grad(x0 + h_g * v_fun), metered_grad(x0 - h_g * v_fun)
        if not (bool(np.all(np.isfinite(gp))) and bool(np.all(np.isfinite(gm)))):
            break
        v_next = _deflate_unit(-((gp - 2.0 * g0 + gm) / (h_g * h_g)), deflate_dirs, u)
        if v_next is None:
            break
        align = abs(float(native.pairwise_dot(v_next, v_fun)))
        v_fun = v_next
        if align >= 0.98:
            break

    # 3-eval 1D exact quartic line-jet along v_fun (reusing free f0 and g1 = g0 . v_fun)
    if rem_fn() < 4:
        return best_x, best_f, v_fun, False
    h = (u ** (1.0 / 6.0)) * s_x
    g1 = float(native.pairwise_dot(g0, v_fun))
    xm1, xp1, xp2 = x0 - h * v_fun, x0 + h * v_fun, x0 + 2.0 * h * v_fun
    fm1, fp1, fp2 = metered_eval(xm1), metered_eval(xp1), metered_eval(xp2)
    for cx, cf in ((xm1, fm1), (xp1, fp1), (xp2, fp2)):
        if cf < best_f:
            best_x, best_f = np.ascontiguousarray(cx, dtype=np.float64), cf
    if not (math.isfinite(fm1) and math.isfinite(fp1) and math.isfinite(fp2)):
        return best_x, best_f, v_fun, best_f < f0

    dm, dp, d2 = (fm1 - f0 + g1 * h) / (h * h), (fp1 - f0 - g1 * h) / (h * h), (fp2 - f0 - 2.0 * g1 * h) / (h * h)
    tau3, k4 = 3.0 * (dp - dm) / h, 2.0 * (d2 - 6.0 * dp + 2.0 * dm) / (h * h)
    lam = (dp + dm) - (k4 * h * h) / 12.0
    if tau3 > 0.0:
        v_fun, tau3 = np.ascontiguousarray(-v_fun, dtype=np.float64), -tau3

    pred = citardauq_barrier_predictor(lam, tau3, k4)
    if not (pred.is_convex_dead_end and lam > 0.0):
        probes: list[float] = []
        if k4 > u and lam > 0.0 and (disc := 0.25 * tau3 * tau3 - (2.0 / 3.0) * lam * k4) >= 0.0:
            t_well = (-0.5 * tau3 + math.sqrt(disc)) / (k4 / 3.0)
            if t_well > 0.0 and math.isfinite(t_well):
                probes.append(t_well)
        if pred.t_plus > 0.0 and math.isfinite(pred.t_plus):
            t_jump = 2.0 * pred.t_plus
            if not probes or abs(t_jump - probes[0]) > 0.1 * max(t_jump, probes[0], u):
                probes.append(t_jump)
        for t_p in probes:
            if rem_fn() <= 0:
                break
            cand = np.ascontiguousarray(x0 + t_p * v_fun, dtype=np.float64)
            if (fc := metered_eval(cand)) < best_f:
                _record_deflate(deflate_dirs, v_fun, x0.shape[0], u)
                return cand, fc, v_fun, True
    if best_f < f0:
        _record_deflate(deflate_dirs, v_fun, x0.shape[0], u)
        return best_x, best_f, v_fun, True
    return best_x, best_f, v_fun, False
