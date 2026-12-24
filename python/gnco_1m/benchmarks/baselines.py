"""Fair 1:1 classical baselines metered under identical OracleBudget + wall-clock cap + RSS."""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from gnco_1m.contracts import FloatArray, OracleBudget, process_rss_bytes


@dataclass(frozen=True)
class BaselineResult:
    """Unified fair comparison metrics matching GNCO1M (evals, wall-clock, tracemalloc, RSS)."""

    method: str
    fun: float
    evals: int
    wall_seconds: float
    peak_memory_bytes: int
    peak_rss_bytes: int = 0


def timed_baseline(
    method: str,
    runner: Callable[[OracleBudget, float], float],
    max_evals: int,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    budget = OracleBudget(max_evals=max_evals)
    tracemalloc.start()
    t0 = time.perf_counter()
    deadline = t0 + max(wall_clock_cap_s, 1e-3)
    best_f = runner(budget, deadline)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return BaselineResult(method, best_f, budget.total_evals, wall, int(peak), process_rss_bytes())


def run_sgd_momentum(
    fg: Callable[[FloatArray], tuple[float, FloatArray]],
    x0: FloatArray,
    max_evals: int,
    lr: float = 1e-2,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    def _run(b: OracleBudget, deadline: float) -> float:
        x, v, best = x0.copy(), np.zeros_like(x0), float("inf")
        while b.remaining >= 1 and time.perf_counter() < deadline:
            b.charge(func=1)
            f, g = fg(x)
            best = min(best, float(f))
            step_lr = min(lr, 1.0 / max(float(np.linalg.norm(g)), 1.0))
            v = 0.9 * v - step_lr * g
            x = x + v
        return best

    return timed_baseline("SGD+Momentum", _run, max_evals, wall_clock_cap_s)


def run_adamw(
    fg: Callable[[FloatArray], tuple[float, FloatArray]],
    x0: FloatArray,
    max_evals: int,
    lr: float = 5e-2,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    def _run(b: OracleBudget, deadline: float) -> float:
        x, m, v, best, t = x0.copy(), np.zeros_like(x0), np.zeros_like(x0), float("inf"), 0
        while b.remaining >= 1 and time.perf_counter() < deadline:
            b.charge(func=1)
            t += 1
            f, g = fg(x)
            best = min(best, float(f))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            x = x * (1.0 - 1e-4 * lr) - lr * (m / (1.0 - 0.9**t)) / (np.sqrt(v / (1.0 - 0.999**t)) + 1e-8)
        return best

    return timed_baseline("AdamW", _run, max_evals, wall_clock_cap_s)


def run_lbfgs(
    fg: Callable[[FloatArray], tuple[float, FloatArray]],
    x0: FloatArray,
    max_evals: int,
    wall_clock_cap_s: float = 10.0,
) -> BaselineResult:
    def _run(b: OracleBudget, deadline: float) -> float:
        best = [float("inf")]

        def wrapped(x: FloatArray) -> tuple[float, FloatArray]:
            if b.remaining <= 0 or time.perf_counter() >= deadline:
                return best[0], np.zeros_like(x)
            b.charge(func=1)
            f, g = fg(x)
            best[0] = min(best[0], float(f))
            return float(f), g

        scipy_minimize(wrapped, x0.copy(), method="L-BFGS-B", jac=True, options={"maxfun": max_evals})
        return best[0]

    return timed_baseline("L-BFGS", _run, max_evals, wall_clock_cap_s)
