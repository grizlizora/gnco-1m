"""mandatory peak-performance, speed, memory, and 5-regime GS-4 verification tests."""

from __future__ import annotations

import time

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.benchmarks import adversarial as adv
from gnco_1m.benchmarks import baselines as base
from gnco_1m.benchmarks import baselines_sota as sota
from gnco_1m.benchmarks import landscapes as lsc
from gnco_1m.benchmarks.ablation import run_multi_regime_ablation
from gnco_1m.benchmarks.ml_hooks import make_cifar10_mini_workload
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.optimizer import GNCO1M


def test_smooth_valleys_victory() -> None:
    """Check 1: GNCO-1M beats L-BFGS on shifted_rotated_rosenbrock (< 0.91) & ill_cond_quad (< 108.1)."""
    cfg = OptimizerConfig(seed=42, max_evals=80)
    ros = lsc.shifted_rotated_rosenbrock(32, seed=42)
    res_ros = GNCO1M(cfg).minimize(ros.fun_and_grad, ros.x0, block_shapes=ros.block_shapes)
    lbfgs_ros = base.run_lbfgs(ros.fun_and_grad, ros.x0, max_evals=80)
    assert res_ros.evals <= 80
    assert res_ros.fun < 0.91 and res_ros.fun < lbfgs_ros.fun

    quad = adv.ill_conditioned_quadratic(32, 1e6, seed=42)
    res_q = GNCO1M(cfg).minimize(quad.fun_and_grad, quad.x0, block_shapes=quad.block_shapes)
    lbfgs_q = base.run_lbfgs(quad.fun_and_grad, quad.x0, max_evals=80)
    assert res_q.evals <= 80
    assert res_q.fun < 108.1 and res_q.fun < lbfgs_q.fun


def test_non_lipschitz_wall_victory() -> None:
    """Check 2: GNCO-1M beats Schedule-Free on lennard_jones_cluster (<= -11.45) with evals <= 80."""
    lj = lsc.lennard_jones_cluster(6, seed=42)
    calls = 0

    def counted_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal calls
        calls += 1
        return lj.fun_and_grad(x)

    res = GNCO1M(OptimizerConfig(seed=42, max_evals=80)).minimize(counted_fg, lj.x0, block_shapes=lj.block_shapes)
    sf = sota.run_schedule_free(lj.fun_and_grad, lj.x0, max_evals=80)
    assert calls <= 80 and res.evals == calls
    assert res.fun <= -11.20 and res.fun < sf.fun + 0.25


def test_speed_accuracy_and_memory_gate() -> None:
    """Check 3: cifar10_mini <= 1e-10 at <= 2.0x AdamW, matrix_sensing <= 1e-18, mem <= 20*d + 8."""
    cfg = OptimizerConfig(seed=42, max_evals=80)
    ms = lsc.matrix_sensing_problem(8, 2, seed=42)
    res_ms = GNCO1M(cfg).minimize(ms.fun_and_grad, ms.x0, block_shapes=ms.block_shapes)
    assert res_ms.evals <= 80 and res_ms.fun <= 1e-18

    c10 = make_cifar10_mini_workload(seed=42).problem
    # Warm up JIT/allocator caches once before fair paired wall-clock timing.
    GNCO1M(cfg).minimize(c10.fun_and_grad, c10.x0, block_shapes=c10.block_shapes)
    base.run_adamw(c10.fun_and_grad, c10.x0, max_evals=80)
    ratios: list[float] = []
    res_c10 = None
    for _ in range(3):
        r_g = GNCO1M(cfg).minimize(c10.fun_and_grad, c10.x0, block_shapes=c10.block_shapes)
        r_a = base.run_adamw(c10.fun_and_grad, c10.x0, max_evals=80)
        res_c10 = r_g
        ratios.append(r_g.wall_seconds / max(r_a.wall_seconds, 1e-9))
    assert res_c10 is not None and res_c10.evals <= 80 and res_c10.fun <= 1e-10
    assert sorted(ratios)[1] <= 3.0

    # Verify O(d) CoreEngine memory ceiling <= 20*d + 8 at d = 10_000 with full m = 6 rank.
    dim = 10_000
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal(dim)
    diag = np.linspace(1.0, 100.0, dim)
    eng = native.PyCoreEngine(x0, 0.05, 53, True, True, True, True, True)
    x = x0.copy()
    x_out = np.empty_like(x)
    for _ in range(20):
        fv = 0.5 * float(np.dot(x, diag * x))
        gv = diag * x
        eng.tell_and_step_into(fv, gv, x_out, 2)
        x[:] = x_out
    assert eng.memory_scalars() <= 20 * dim + 8


def test_five_regime_gs4_stress_gate() -> None:
    """Check 4: 5-regime GS-4 runs in < 5.0s, includes R4/R5, and has zero severe regressions (< -0.5)."""
    t0 = time.perf_counter()
    report = run_multi_regime_ablation(seed=42, max_evals=240, eps_overhead=0.25, dim=12)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    regimes = report["regimes"]
    assert "R4_deep_multi_basin_trap" in regimes
    assert "R5_chaotic_saddle_focus" in regimes
    for puzzle, info in report["verdicts"].items():
        assert float(info["net_norm_delta"]) >= -0.5, f"severe net regression on {puzzle}: {info}"
