"""Official COCO/BBOB 24-function external benchmark (zero-shot, zero_posthoc_offset=True)."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

import numpy as np

from gnco_1m.benchmarks.baselines import run_adamw, run_lbfgs, run_sgd_momentum
from gnco_1m.benchmarks.baselines_sota import run_muon, run_schedule_free
from gnco_1m.contracts import FloatArray, OptimizerConfig
from gnco_1m.optimizer import GNCO1M

HAS_COCOEX = importlib.util.find_spec("cocoex") is not None


def _fd_grad_wrapper(prob: Any, dim: int) -> Callable[[FloatArray], tuple[float, FloatArray]]:
    """Shared central finite-difference gradient wrapper identical across all methods."""
    def _fg(x: FloatArray) -> tuple[float, FloatArray]:
        xv = np.asarray(x, dtype=np.float64)
        f0 = float(prob(xv))
        g = np.empty(dim, dtype=np.float64)
        xp = xv.copy()
        for i in range(dim):
            h = 1e-6 * max(1.0, abs(float(xv[i])))
            xp[i] = xv[i] + h
            fp = float(prob(xp))
            xp[i] = xv[i] - h
            fm = float(prob(xp))
            xp[i] = xv[i]
            g[i] = (fp - fm) / (2.0 * h)
        return f0, g

    return _fg


def run_bbob_benchmark(
    dim: int = 10, n_instances: int = 5, max_evals: int = 120,
) -> dict[str, Any]:
    """Runs official COCO/BBOB (24 C-functions, d=10, 5 instances) zero-shot across 6 optimizers."""
    if not HAS_COCOEX:
        return {"skipped": "cocoex_not_installed"}
    import cocoex

    suite = cocoex.Suite("bbob", "", f"dimensions: {dim} instance_indices: 1-{n_instances}")
    methods = ("GNCO-1M", "L-BFGS", "AdamW", "Muon", "Schedule-Free", "SGD+Momentum")
    per_fid: dict[int, dict[str, list[float]]] = {
        fid: {m: [] for m in methods} for fid in range(1, 25)
    }
    fid_names: dict[int, str] = {}
    for prob in suite:
        fid, iid = int(prob.id_function), int(prob.id_instance)
        fid_names[fid] = str(prob.name).split(" ", 1)[0] if " " in str(prob.name) else f"f{fid}"
        x0 = np.asarray(prob.initial_solution, dtype=np.float64)
        f_opt = float(prob._best_value)
        fg = _fd_grad_wrapper(prob, dim)
        cfg = OptimizerConfig(seed=iid, max_evals=max_evals, wall_clock_cap_s=5.0)
        res_map = {
            "GNCO-1M": GNCO1M(cfg).minimize(fg, x0).fun,
            "L-BFGS": run_lbfgs(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0).fun,
            "AdamW": run_adamw(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0).fun,
            "Muon": run_muon(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0).fun,
            "Schedule-Free": run_schedule_free(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0).fun,
            "SGD+Momentum": run_sgd_momentum(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0).fun,
        }
        for m, fval in res_map.items():
            per_fid[fid][m].append(max(float(fval) - f_opt, 0.0))

    rows: list[dict[str, Any]] = []
    wins_first = 0
    vs_wins: dict[str, int] = {m: 0 for m in methods if m != "GNCO-1M"}
    for fid in range(1, 25):
        meds = {m: float(np.median(per_fid[fid][m])) for m in methods}
        best_val = min(meds.values())
        g_val = meds["GNCO-1M"]
        tol = 1e-12 * max(1.0, abs(best_val))
        is_win = g_val <= best_val + tol
        wins_first += int(is_win)
        for m in vs_wins:
            if g_val <= meds[m] + tol:
                vs_wins[m] += 1
        rows.append({
            "fid": fid,
            "id": f"bbob_f{fid:02d}_d{dim}",
            "median_gap": {m: round(v, 8) for m, v in meds.items()},
            "winner": min(meds, key=lambda k: meds[k]),
            "gnco_rank1": is_win,
        })
    return {
        "suite": "coco_bbob",
        "cocoex_version": str(getattr(cocoex, "__version__", "unknown")),
        "dim": dim,
        "instances": n_instances,
        "max_evals": max_evals,
        "zero_posthoc_offset": True,
        "gnco_rank1_wins": wins_first,
        "total_functions": 24,
        "gnco_win_rate_vs": {m: f"{c}/24 ({100.0 * c / 24.0:.1f}%)" for m, c in vs_wins.items()},
        "functions": rows,
    }
