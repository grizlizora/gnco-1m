"""Official Moré-Garbow-Hillstrom (1981, ACM TOMS 566) 10-problem runner."""

from __future__ import annotations

from typing import Any

from gnco_1m.benchmarks.baselines import run_adamw, run_lbfgs
from gnco_1m.benchmarks.baselines_sota import run_schedule_free
from gnco_1m.benchmarks.external_mgh_defs import get_mgh_problems
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.optimizer import GNCO1M


def run_mgh_benchmark(max_evals: int = 100, seed: int = 42) -> dict[str, Any]:
    """Runs 10 Moré-Garbow-Hillstrom nonlinear least-squares classics zero-shot across 4 methods."""
    methods = ("GNCO-1M", "L-BFGS", "AdamW", "Schedule-Free")
    rows: list[dict[str, Any]] = []
    wins_first = 0
    vs_wins: dict[str, int] = {m: 0 for m in methods if m != "GNCO-1M"}

    for prob in get_mgh_problems():
        cfg = OptimizerConfig(seed=seed, max_evals=max_evals, wall_clock_cap_s=5.0)
        res = {
            "GNCO-1M": float(GNCO1M(cfg).minimize(prob.fg, prob.x0.copy()).fun),
            "L-BFGS": float(run_lbfgs(prob.fg, prob.x0.copy(), max_evals=max_evals, wall_clock_cap_s=5.0).fun),
            "AdamW": float(run_adamw(prob.fg, prob.x0.copy(), max_evals=max_evals, wall_clock_cap_s=5.0).fun),
            "Schedule-Free": float(
                run_schedule_free(prob.fg, prob.x0.copy(), max_evals=max_evals, wall_clock_cap_s=5.0).fun
            ),
        }
        best_v = min(res.values())
        g_v = res["GNCO-1M"]
        tol = 1e-12 * max(1.0, abs(best_v))
        is_win = g_v <= best_v + tol
        wins_first += int(is_win)
        for m in vs_wins:
            if g_v <= res[m] + tol:
                vs_wins[m] += 1
        rows.append({
            "problem": prob.name,
            "dim": prob.dim,
            "fun": {m: round(v, 10) for m, v in res.items()},
            "winner": min(res, key=lambda k: res[k]),
            "gnco_rank1": is_win,
        })

    return {
        "suite": "more_garbow_hillstrom_1981",
        "max_evals": max_evals,
        "seed": seed,
        "zero_posthoc_offset": True,
        "gnco_rank1_wins": wins_first,
        "total_functions": len(rows),
        "gnco_win_rate_vs": {m: f"{c}/{len(rows)} ({100.0 * c / len(rows):.1f}%)" for m, c in vs_wins.items()},
        "problems": rows,
    }
