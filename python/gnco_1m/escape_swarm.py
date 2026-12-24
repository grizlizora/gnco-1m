"""Multi-Scale Orthogonal Cauchy-Levy WFR Basin-Hopping + 3-step BB Quench."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, OptimizerConfig


def _ess_from_vals(vals: list[float]) -> float:
    fin = [v for v in vals if math.isfinite(v)]
    if len(fin) < 2:
        return 1.0
    _, _, ess = native.wfr_solve_ess_beta(fin, 0.5)
    return float(ess) / float(len(fin))


def run_gap4_swarm_escape(
    metered_fg: Callable[[FloatArray], tuple[float, FloatArray]],
    best_x: FloatArray,
    best_f: float,
    grad_curr: FloatArray,
    basis_q: list[FloatArray],
    rayleigh_lambda: float,
    rem_fn: Callable[[], int],
    cfg: OptimizerConfig,
    pull_idx: int,
) -> tuple[FloatArray, float, float]:
    """Orthogonal Cauchy-Levy WFR basin-hopping with 3-step Barzilai-Borwein local quench."""
    _ = grad_curr
    d = max(best_x.shape[0], 1)
    u = native.u_mach_for_bits(cfg.mantissa_bits)
    rng = np.random.default_rng(cfg.seed + pull_idx * 1009 + 7)
    r_base = max(
        1.0 / math.sqrt(max(abs(rayleigh_lambda), 1.0)),
        float(np.linalg.norm(best_x)) / math.sqrt(float(d)),
        1.0,
    )
    vals: list[float] = [best_f]
    hop = 0
    while rem_fn() >= 4:
        hop += 1
        resp = native.wfr_orthogonal_respawn(
            best_x, basis_q[: cfg.subspace_rank], 1.0, cfg.seed + pull_idx * 1009 + hop * 31
        )
        u_raw = resp - best_x
        u_nrm = float(np.linalg.norm(u_raw))
        if u_nrm <= u:
            u_raw = rng.standard_normal(d)
            u_nrm = max(float(np.linalg.norm(u_raw)), u)
        u_dir = u_raw / u_nrm
        rad = r_base * (0.5 + math.asinh(abs(float(rng.standard_cauchy()))))
        x_q = np.ascontiguousarray(best_x + rad * u_dir, dtype=np.float64)
        f_q, g_q = metered_fg(x_q)
        if math.isfinite(f_q):
            vals.append(f_q)
        if f_q < best_f:
            return x_q, f_q, _ess_from_vals(vals)
        if not math.isfinite(f_q) or not bool(np.all(np.isfinite(g_q))):
            continue

        g_nrm = float(np.linalg.norm(g_q))
        alpha = min(r_base / max(g_nrm, u), 1.0)
        for _ in range(3):
            if rem_fn() <= 0 or g_nrm <= u:
                break
            s_q = np.ascontiguousarray(-alpha * g_q, dtype=np.float64)
            x_n = np.ascontiguousarray(x_q + s_q, dtype=np.float64)
            f_n, g_n = metered_fg(x_n)
            if math.isfinite(f_n):
                vals.append(f_n)
            if f_n < best_f:
                return x_n, f_n, _ess_from_vals(vals)
            if not math.isfinite(f_n) or not bool(np.all(np.isfinite(g_n))):
                alpha *= 0.25
                continue
            if f_n < f_q:
                y_q = g_n - g_q
                sy = float(native.pairwise_dot(s_q, y_q))
                s_sq = float(native.pairwise_dot(s_q, s_q))
                y_sq = float(native.pairwise_dot(y_q, y_q))
                g_nrm = float(np.linalg.norm(g_n))
                if sy > math.sqrt(u) * math.sqrt(max(s_sq * y_sq, 0.0)):
                    alpha = s_sq / sy
                else:
                    alpha *= 1.5
                alpha = max(u, min(alpha, 10.0 * r_base / max(g_nrm, u)))
                x_q, f_q, g_q = x_n, f_n, g_n
            else:
                alpha *= 0.25
    return best_x, best_f, _ess_from_vals(vals)
