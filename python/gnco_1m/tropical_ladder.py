"""Gap 4: Tropical-Entropic Ladder (T_1 = 0 Moreau branch + Lambda_m scaling + replica exchange)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, validate_vector


def moreau_tropical_branch(
    eval_fn: Callable[[FloatArray], float],
    x: FloatArray,
    tau: float,
    probe_offsets: list[FloatArray],
    f0: float | None = None,
) -> tuple[float, FloatArray]:
    """Pure T_1 == 0 Moreau envelope u_tau^(0)(x) = inf_y {f(y) + ||x-y||^2 / (2*tau)}.
    Accepts cached f0 to eliminate redundant eval_fn(x) calls."""
    xv = validate_vector(x, name="x")
    inv_2tau = 0.5 / max(tau, native.u_mach_for_bits(53))
    best_env = float(f0) if f0 is not None else float(eval_fn(xv))
    best_y = xv
    for delta in probe_offsets:
        y = xv + delta
        if not bool(np.all(np.isfinite(y))):
            continue
        d_sq = float(native.pairwise_dot(delta, delta))
        fy = float(eval_fn(y))
        env = fy + inv_2tau * d_sq
        if math.isfinite(env) and env < best_env:
            best_env, best_y = env, y
    return best_env, best_y


def tropical_entropic_ladder(
    eval_fn: Callable[[FloatArray], float],
    x_branches: list[FloatArray],
    taus: list[float],
    diag_curv: FloatArray,
    probe_offsets: list[FloatArray],
    seed: int = 42,
    f0_branches: list[float] | None = None,
) -> tuple[list[FloatArray], list[float], list[float]]:
    """Evaluates tropical T1=0 branch (m=0) + Lambda_m-scaled branches + replica exchange."""
    curv = np.maximum(validate_vector(diag_curv, name="diag_curv"), 0.0)
    rng = np.random.default_rng(seed)
    updated_x: list[FloatArray] = []
    temps: list[float] = []
    vals: list[float] = []

    for m, (xb, tau) in enumerate(zip(x_branches, taus, strict=True)):
        f0_m = f0_branches[m] if f0_branches is not None and m < len(f0_branches) else None
        if m == 0:
            env_val, y_best = moreau_tropical_branch(eval_fn, xb, tau, probe_offsets, f0=f0_m)
            temps.append(0.0)
            updated_x.append(y_best)
            vals.append(env_val)
        else:
            lambda_m = float(np.sum(np.log1p(max(tau, 0.0) * curv)))
            temp_m = 1.0 / max(lambda_m, 1.0)
            temps.append(temp_m)
            cand_vals = np.array([float(eval_fn(xb + d)) for d in probe_offsets], dtype=np.float64)
            fin_mask = np.isfinite(cand_vals)
            if np.any(fin_mask):
                v_min = float(np.min(cand_vals[fin_mask]))
                w = np.where(fin_mask, np.exp(-np.where(fin_mask, cand_vals - v_min, 0.0) / max(temp_m, 1e-12)), 0.0)
                w /= float(np.sum(w))
                chosen = xb + sum((float(wi) * di for wi, di in zip(w, probe_offsets, strict=True)), np.zeros_like(xb))
            else:
                chosen = xb.copy()
            updated_x.append(chosen)
            fc = float(eval_fn(chosen))
            vals.append(fc if math.isfinite(fc) else float("inf"))

    for m in range(1, len(updated_x)):
        f0, fm = vals[0], vals[m]
        if math.isfinite(fm) and fm < f0:
            updated_x[0], updated_x[m] = updated_x[m], updated_x[0]
            vals[0], vals[m] = fm, f0
        elif (
            math.isfinite(fm)
            and math.isfinite(f0)
            and temps[m] > 0.0
            and float(rng.random()) < 0.1 * math.exp(-(fm - f0) / temps[m])
        ):
            updated_x[m] = updated_x[0].copy()
    return updated_x, vals, temps
