"""Fair 4-tier benchmark harness: shifted+rotated, live CEC2013, equal wall-clock, GS-4 ablation."""

from __future__ import annotations

from typing import Any

import numpy as np

from gnco_1m.benchmarks import adversarial as adv
from gnco_1m.benchmarks import baselines as base
from gnco_1m.benchmarks import baselines_sota as sota
from gnco_1m.benchmarks import landscapes as lsc
from gnco_1m.benchmarks.ablation import run_ablation_study, run_multi_regime_ablation
from gnco_1m.benchmarks.cec2013 import CEC2013Function
from gnco_1m.benchmarks.landscapes import BenchmarkProblem
from gnco_1m.benchmarks.ml_hooks import make_cifar10_mini_workload, make_nanogpt_mini_workload
from gnco_1m.contracts import DeviceKind, FloatArray, OptimizerConfig
from gnco_1m.kernels import detect_device
from gnco_1m.optimizer import GNCO1M

__all__ = ["compare_on_problem", "run_ablation_study", "run_benchmark_suite", "run_multi_regime_ablation"]


def _make_cec2013_problem(func_id: int, seed: int) -> tuple[BenchmarkProblem, CEC2013Function]:
    fn = CEC2013Function(func_id)
    rng = np.random.default_rng(seed + func_id * 31)
    lo, hi = fn.bounds
    x0 = rng.uniform(0.1 * lo, 0.1 * hi, size=fn.dim)
    spsa_rng = np.random.default_rng(seed + func_id * 97)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        xc = np.clip(x, lo, hi)
        val = fn(xc)
        delta = spsa_rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=fn.dim)
        h = 1e-3 * max(1.0, float(np.linalg.norm(xc)) / np.sqrt(fn.dim))
        grad = ((fn(np.clip(xc + h * delta, lo, hi)) - fn(np.clip(xc - h * delta, lo, hi))) / (2.0 * h)) * delta
        return val, np.ascontiguousarray(grad, dtype=np.float64)

    return BenchmarkProblem(f"cec2013_F{func_id}", fn.dim, fg, x0, 0.0, None), fn


def compare_on_problem(
    problem: BenchmarkProblem, max_evals: int = 120, seed: int = 42,
    device: DeviceKind = "auto", wall_clock_cap_s: float = 5.0,
) -> dict[str, Any]:
    """Runs GNCO-1M and all 7 baselines under identical max_evals AND equal wall_clock_cap_s."""
    cfg = OptimizerConfig(seed=seed, max_evals=max_evals, device=device, wall_clock_cap_s=wall_clock_cap_s)
    gnco = GNCO1M(cfg).minimize(problem.fun_and_grad, problem.x0, block_shapes=problem.block_shapes)
    fg, x0 = problem.fun_and_grad, problem.x0
    baselines: list[base.BaselineResult] = [
        base.run_sgd_momentum(fg, x0, max_evals, wall_clock_cap_s=wall_clock_cap_s),
        base.run_adamw(fg, x0, max_evals, wall_clock_cap_s=wall_clock_cap_s),
        base.run_lbfgs(fg, x0, max_evals, wall_clock_cap_s=wall_clock_cap_s),
        sota.run_sam(fg, x0, max_evals, wall_clock_cap_s=wall_clock_cap_s),
        sota.run_muon(fg, x0, max_evals, wall_clock_cap_s=wall_clock_cap_s, block_shapes=problem.block_shapes),
        sota.run_schedule_free(fg, x0, max_evals, wall_clock_cap_s=wall_clock_cap_s),
        sota.run_separable_es(fg, x0, max_evals, seed=seed, wall_clock_cap_s=wall_clock_cap_s),
    ]
    rows: dict[str, Any] = {
        "GNCO-1M": {
            "fun": gnco.fun, "evals": gnco.evals, "wall_s": gnco.wall_seconds,
            "peak_mem_b": gnco.peak_memory_bytes, "peak_rss_b": gnco.peak_rss_bytes,
            "amortized_ratio": gnco.amortized_ratio,
        },
        **{
            b.method: {
                "fun": b.fun, "evals": b.evals, "wall_s": b.wall_seconds,
                "peak_mem_b": b.peak_memory_bytes, "peak_rss_b": b.peak_rss_bytes,
            }
            for b in baselines
        },
    }
    return {"problem": problem.name, "dim": problem.dim, "f_opt": problem.f_opt, "methods": rows}


def run_benchmark_suite(suite: str = "smoke", seed: int = 42, device: DeviceKind = "auto") -> dict[str, Any]:
    """Runs honest shifted+rotated, stress, live CEC2013, and structured GS-4 ablation (K8)."""
    dev = detect_device(device)
    results: list[dict[str, Any]] = []
    if suite in ("smoke", "all"):
        probs = [
            lsc.shifted_rotated_rastrigin(32, seed), lsc.shifted_rotated_rosenbrock(32, seed),
            lsc.shifted_rotated_ackley(32, seed), lsc.shifted_rotated_griewank(32, seed),
            lsc.matrix_sensing_problem(8, 2, seed), lsc.lennard_jones_cluster(6, seed),
            make_nanogpt_mini_workload(seed=seed).problem, make_cifar10_mini_workload(seed=seed).problem,
        ]
        results.extend(compare_on_problem(p, max_evals=80, seed=seed, device=device) for p in probs)
    if suite in ("stress", "all"):
        stress = [
            adv.wide_vs_deep_trap(32, seed), adv.curved_hairpin_bridge(32, seed),
            adv.bf16_swamping_trap(32, seed), adv.ill_conditioned_quadratic(32, 1e6, seed),
            adv.strict_saddle_trap(32, seed),
        ]
        results.extend(compare_on_problem(p, max_evals=80, seed=seed, device=device) for p in stress)
    if suite in ("cec2013", "all"):
        for fid in (1, 13, 15):
            prob, handle = _make_cec2013_problem(fid, seed)
            try:
                results.append(compare_on_problem(prob, max_evals=40, seed=seed, device=device))
            finally:
                handle.close()
    ablation_out = None
    if suite in ("ablation", "all"):
        ablation_out = run_multi_regime_ablation(seed=seed, max_evals=240, eps_overhead=0.25, dim=12)
    return {"suite": suite, "seed": seed, "device": dev.backend, "comparisons": results, "ablation": ablation_out}
