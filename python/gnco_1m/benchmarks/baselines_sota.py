"""Fair 1:1 SOTA baselines: SAM, Muon (Newton-Schulz), Schedule-Free, and honest Separable-ES."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from gnco_1m.benchmarks.baselines import BaselineResult, timed_baseline
from gnco_1m.contracts import FloatArray, OracleBudget


def run_sam(
    fg: Callable[[FloatArray], tuple[float, FloatArray]],
    x0: FloatArray,
    max_evals: int,
    rho: float = 0.05,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    """Sharpness-Aware Minimization (honestly charges 2 evals per step)."""
    def _run(b: OracleBudget, deadline: float) -> float:
        x, m, best = x0.copy(), np.zeros_like(x0), float("inf")
        while b.remaining >= 2 and time.perf_counter() < deadline:
            b.charge(func=1)
            f, g = fg(x)
            best = min(best, float(f))
            eps = (rho / max(float(np.linalg.norm(g)), 1e-12)) * g
            b.charge(func=1)
            _, g_adv = fg(x + eps)
            m = 0.9 * m - min(1e-2, 1.0 / max(float(np.linalg.norm(g_adv)), 1.0)) * g_adv
            x = x + m
        return best

    return timed_baseline("SAM", _run, max_evals, wall_clock_cap_s)


def run_muon(
    fg: Callable[[FloatArray], tuple[float, FloatArray]], x0: FloatArray, max_evals: int,
    lr: float = 5e-2, wall_clock_cap_s: float = 10.0,
    block_shapes: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> BaselineResult:
    """Newton-Schulz 5-step orthogonalized momentum (KellerJordan_Muon) on true 2D block shapes."""
    def _ns5(mat: np.ndarray) -> np.ndarray:
        tr = mat.shape[0] > mat.shape[1]
        x = np.asarray((mat.T if tr else mat) / max(float(np.linalg.norm(mat)), 1e-12), dtype=np.float64)
        for _ in range(5):
            a = x @ x.T
            x = np.asarray(3.4445 * x - 4.7750 * (a @ x) + 2.0315 * (a @ (a @ x)), dtype=np.float64)
        return x.T if tr else x

    def _run(b: OracleBudget, deadline: float) -> float:
        x, mom, best, d = x0.copy(), np.zeros_like(x0), float("inf"), x0.shape[0]
        use_blocks = bool(block_shapes and sum(r * c for r, c in block_shapes) == d)
        side, cols = max(1, int(np.sqrt(d))), d // max(1, int(np.sqrt(d)))
        while b.remaining >= 1 and time.perf_counter() < deadline:
            b.charge(func=1)
            f, g = fg(x)
            best = min(best, float(f))
            mom, upd = 0.95 * mom + g, np.empty_like(mom)
            if use_blocks and block_shapes is not None:
                off = 0
                for r, c in block_shapes:
                    sz, sl = r * c, mom[off : off + r * c]
                    upd[off : off + sz] = (
                        (_ns5(sl.reshape(r, c)) * float(np.sqrt(max(1.0, r / c)))).ravel()
                        if (r >= 2 and c >= 2) else (sl / max(float(np.linalg.norm(sl)), 1.0))
                    )
                    off += sz
            elif side >= 2 and cols >= 2:
                n_mat = side * cols
                upd[:n_mat] = _ns5(mom[:n_mat].reshape(side, cols)).ravel()
                if n_mat < d:
                    upd[n_mat:] = mom[n_mat:] / max(float(np.linalg.norm(mom[n_mat:])), 1.0)
            else:
                upd = mom / max(float(np.linalg.norm(mom)), 1.0)
            x = x - lr * upd
        return best

    return timed_baseline("Muon", _run, max_evals, wall_clock_cap_s)


def run_schedule_free(
    fg: Callable[[FloatArray], tuple[float, FloatArray]],
    x0: FloatArray,
    max_evals: int,
    lr: float = 5e-2,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    """Schedule-Free AdamW (Defazio et al. 2024)."""
    def _run(b: OracleBudget, deadline: float) -> float:
        z, x_avg, v, best, k = x0.copy(), x0.copy(), np.zeros_like(x0), float("inf"), 0
        while b.remaining >= 1 and time.perf_counter() < deadline:
            b.charge(func=1)
            k += 1
            f, g = fg(0.9 * x_avg + 0.1 * z)
            best = min(best, float(f))
            v = 0.999 * v + 0.001 * (g * g)
            z = z - lr * g / (np.sqrt(v / (1.0 - 0.999**k)) + 1e-8)
            x_avg = x_avg + (1.0 / k) * (z - x_avg)
        return best

    return timed_baseline("Schedule-Free", _run, max_evals, wall_clock_cap_s)


def run_separable_es(
    fg: Callable[[FloatArray], tuple[float, FloatArray]],
    x0: FloatArray,
    max_evals: int,
    seed: int = 42,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    """Honest antithetic Separable-ES baseline (diagonal covariance adaptation, zero mislabeling)."""
    def _run(b: OracleBudget, deadline: float) -> float:
        rng = np.random.default_rng(seed)
        x, sigma_vec, best = x0.copy(), np.full_like(x0, 0.1), float("inf")
        while b.remaining >= 2 and time.perf_counter() < deadline:
            eps = rng.standard_normal(x.shape[0])
            b.charge(func=1)
            fp = float(fg(x + sigma_vec * eps)[0])
            b.charge(func=1)
            fm = float(fg(x - sigma_vec * eps)[0])
            best = min(best, fp, fm)
            score = (fp - fm) / max(abs(fp) + abs(fm), 1.0)
            x = x - 0.1 * score * sigma_vec * eps
            sigma_vec = np.clip(sigma_vec * np.exp(0.05 * (eps * eps - 1.0) * (-abs(score))), 1e-4, 2.0)
        return best

    return timed_baseline("Separable-ES", _run, max_evals, wall_clock_cap_s)
