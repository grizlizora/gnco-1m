"""GS-4 multi-regime 9-puzzle ablation with dual certificate & honest cross-regime verdicts."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np

from gnco_1m.benchmarks.adversarial import curved_hairpin_bridge
from gnco_1m.benchmarks.landscapes import BenchmarkProblem, shifted_rotated_rastrigin
from gnco_1m.benchmarks.stress_regimes import chaotic_saddle_focus, deep_multi_basin_trap
from gnco_1m.contracts import FloatArray, OptimizerConfig, PuzzleAblation
from gnco_1m.optimizer import GNCO1M

PUZZLE_FIELDS: tuple[str, ...] = (
    "dual_cert", "mountain_pass", "structured_lift", "wfr_dpp", "chaos_filter",
    "energy_ledger", "phase_switcher", "credit_amortizer", "autodetector",
)


def structured_ablation_problem(
    dim: int, seed: int
) -> tuple[BenchmarkProblem, tuple[FloatArray, FloatArray, FloatArray]]:
    """Indefinite quadratic + quartic problem with certified global lower bound and barriers."""
    rng = np.random.default_rng(seed + 909)
    a = np.where(np.arange(dim) % 2 == 0, -2.5, 3.0).astype(np.float64)
    b = rng.uniform(-0.5, 0.5, size=dim)
    c = rng.uniform(0.8, 1.8, size=dim)
    x0 = rng.uniform(-2.0, 2.0, size=dim)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        val = float(np.sum(0.5 * a * x**2 + b * x + 0.25 * c * x**4))
        return val, np.ascontiguousarray(a * x + b + c * (x**3), dtype=np.float64)

    return BenchmarkProblem("structured_indefinite_quartic", dim, fg, x0, float("-inf"), None), (a, b, c)


def run_ablation_study(
    problem: BenchmarkProblem,
    max_evals: int = 160,
    seed: int = 42,
    cert_quad_quartic: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    eps_overhead: float = 0.25,
) -> dict[str, Any]:
    """Single-regime GS-4 ablation returning signed deltas, certification, and overhead ratio."""
    full_res = GNCO1M(OptimizerConfig(seed=seed, max_evals=max_evals, eps_overhead=eps_overhead)).minimize(
        problem.fun_and_grad, problem.x0, cert_quad_quartic=cert_quad_quartic
    )
    ablations: dict[str, dict[str, float | bool]] = {}
    for name in PUZZLE_FIELDS:
        cfg_ab = OptimizerConfig(
            seed=seed, max_evals=max_evals, eps_overhead=eps_overhead,
            ablation=replace(PuzzleAblation(), **{name: False}),
        )
        res = GNCO1M(cfg_ab).minimize(problem.fun_and_grad, problem.x0, cert_quad_quartic=cert_quad_quartic)
        ablations[f"without_{name}"] = {
            "fun": res.fun, "delta_fun": res.fun - full_res.fun, "delta_vs_full": res.fun - full_res.fun,
            "evals": float(res.evals), "delta_evals": float(res.evals - full_res.evals),
            "wall_s": res.wall_seconds, "delta_wall_s": res.wall_seconds - full_res.wall_seconds,
            "certified": res.certificate.certified, "amortized_ratio": res.amortized_ratio,
        }
    return {
        "problem": problem.name, "dim": problem.dim, "full_fun": full_res.fun,
        "full_evals": full_res.evals, "full_wall_s": full_res.wall_seconds,
        "full_certified": full_res.certificate.certified, "full_amortized_ratio": full_res.amortized_ratio,
        "ablations": ablations,
    }


def _classify_verdict(
    name: str, regimes: dict[str, dict[str, Any]], eps_overhead: float
) -> dict[str, Any]:
    """Honest cross-regime verdict classifier (Principle 6: zero rigging)."""
    key = f"without_{name}"
    deltas: dict[str, float] = {}
    norm_sum, strict_gain, strict_reg, guards_cert, guards_budget = 0.0, False, False, False, False
    for r_id, rep in regimes.items():
        row = rep["ablations"][key]
        df = float(row["delta_fun"])
        deltas[r_id] = df
        scale = max(1.0, abs(float(rep["full_fun"])))
        tol = 1e-9 * scale
        norm_sum += df / scale
        if df > tol:
            strict_gain = True
        elif df < -tol:
            strict_reg = True
        if bool(rep["full_certified"]) and not bool(row["certified"]):
            guards_cert = True
        cap_r = 1.0 + eps_overhead + 1e-6
        if float(row["amortized_ratio"]) > cap_r and float(rep["full_amortized_ratio"]) <= cap_r:
            guards_budget = True

    if (guards_cert or guards_budget) and not (strict_reg and norm_sum < -1e-6):
        verdict = "CERT_OR_BUDGET_GUARD"
    elif strict_gain and norm_sum > 0.0:
        verdict = "EFFECTIVE"
    elif strict_reg and norm_sum < 0.0:
        verdict = "NET_REGRESSION"
    else:
        verdict = "ZERO_MEASURED_GAIN"
    return {"verdict": verdict, "net_norm_delta": norm_sum, "delta_fun_by_regime": deltas}


def run_multi_regime_ablation(
    seed: int = 42,
    max_evals: int = 240,
    eps_overhead: float = 0.25,
    dim: int = 12,
) -> dict[str, Any]:
    """GS-4 5-regime ablation: R1 quartic, R2 Rastrigin, R3 Hairpin, R4 Multi-Basin Trap, R5 Chaotic Saddle."""
    t0 = time.perf_counter()
    r1_prob, r1_cert = structured_ablation_problem(dim, seed)
    r2_prob = shifted_rotated_rastrigin(dim, seed)
    r3_prob = curved_hairpin_bridge(dim, seed)
    r4_prob = deep_multi_basin_trap(dim, seed)
    r5_prob = chaotic_saddle_focus(dim, seed)
    regimes = {
        "R1_structured_quartic": run_ablation_study(r1_prob, max_evals, seed, r1_cert, eps_overhead),
        "R2_rastrigin": run_ablation_study(r2_prob, max_evals, seed, None, eps_overhead),
        "R3_hairpin_bridge": run_ablation_study(r3_prob, max_evals, seed, None, eps_overhead),
        "R4_deep_multi_basin_trap": run_ablation_study(r4_prob, max_evals, seed, None, eps_overhead),
        "R5_chaotic_saddle_focus": run_ablation_study(r5_prob, max_evals, seed, None, eps_overhead),
    }
    verdicts = {name: _classify_verdict(name, regimes, eps_overhead) for name in PUZZLE_FIELDS}
    return {
        "seed": seed, "dim": dim, "max_evals": max_evals, "eps_overhead": eps_overhead,
        "total_wall_s": time.perf_counter() - t0,
        "full_certified": regimes["R1_structured_quartic"]["full_certified"],
        "regimes": regimes, "verdicts": verdicts,
    }
