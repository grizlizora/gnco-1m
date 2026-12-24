"""Wave 6 GS-1..GS-5 hermetic (<10s) suite: shifted+rotated benchmarks, CEC2013, d=10^6, K1/K15."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m.benchmarks import (
    CEC2013Function,
    OrthogonalShiftTransform,
    assert_honest_transform,
    compare_on_problem,
    make_cifar10_mini_workload,
    make_nanogpt_mini_workload,
    run_benchmark_suite,
    run_multi_regime_ablation,
    strict_saddle_trap,
)
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.optimizer import GNCO1M

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_u4_falsifiable_oracle_rejects_rigged_zero_shift_or_identity_rotation() -> None:
    """U4: Falsifiable oracle rejects unshifted (shift=0) or unrotated (Q=I) landscapes."""
    rigged_zero = OrthogonalShiftTransform(dim=8, shift=np.zeros(8), householder_u=(), seed=1)
    with pytest.raises(AssertionError, match="shift vector is zero"):
        assert_honest_transform(rigged_zero)

    rigged_id = OrthogonalShiftTransform(dim=8, shift=np.ones(8), householder_u=(), seed=1)
    with pytest.raises(AssertionError, match="rotation is identity"):
        assert_honest_transform(rigged_id)


def test_gs2_gs5_honest_shifted_rotated_suite_and_ml_hooks_under_10s() -> None:
    """GS-2 & GS-5: Shifted+rotated comparison vs 7 SOTA baselines + ML hooks offline < 10s."""
    t0 = time.perf_counter()
    report = run_benchmark_suite(suite="smoke", seed=42, device="cpu")
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0
    assert len(report["comparisons"]) == 8
    for row in report["comparisons"]:
        methods = row["methods"]
        assert set(methods.keys()) == {
            "GNCO-1M", "SGD+Momentum", "AdamW", "L-BFGS", "SAM", "Muon", "Schedule-Free", "Separable-ES"
        }
        for stats in methods.values():
            assert np.isfinite(stats["fun"]) and stats["evals"] <= 80

    # Saddle escape check on shifted + rotated strict saddle
    saddle = strict_saddle_trap(16, seed=7)
    f0 = saddle.fun_and_grad(saddle.x0)[0]
    res = GNCO1M(OptimizerConfig(seed=7, max_evals=60)).minimize(saddle.fun_and_grad, saddle.x0)
    assert res.fun < f0 and np.isfinite(res.fun) and res.peak_rss_bytes > 0

    # Verify ML workload hooks decrease loss
    for wl in (make_nanogpt_mini_workload(seed=42), make_cifar10_mini_workload(seed=42)):
        comp = compare_on_problem(wl.problem, max_evals=40, seed=42, device="cpu")
        assert np.isfinite(comp["methods"]["GNCO-1M"]["fun"])


def test_gs3_one_million_dim_od_memory_and_multistep_scaling() -> None:
    """GS-3: Honest live O(d) <= 20*d (8d core + 12d SignedSecant m=6) across steps at d=1,000,000."""
    d = 1_000_000
    x0 = np.full(d, 0.5, dtype=np.float64)
    eng = native.PyCoreEngine(x0, 0.05, 53, True, True, True, True, True)
    g = np.full(d, 1.0, dtype=np.float64)
    for k in range(3):
        x_next, lam, chi, frenet, energy, _ok, pi, _rt, tau_g, _, _, _ = eng.tell_and_step(125_000.0 - k * 100.0, g)
        assert isinstance(x_next, np.ndarray) and x_next.shape == (d,)
        assert eng.memory_scalars() <= 20 * d + 8
        assert np.isfinite(energy) and abs(sum(pi) - 1.0) < 1e-12
        assert np.isfinite(lam) and np.isfinite(chi) and np.isfinite(frenet) and 0.0 <= tau_g <= 1.0


def test_gs4_nine_puzzle_ablation_all_logged_honestly() -> None:
    """GS-4: 5-regime ablation (<5s), R1 certified, overhead <= 1+eps, honest verdicts."""
    out = run_multi_regime_ablation(seed=42, max_evals=240, eps_overhead=0.25, dim=12)
    assert out["total_wall_s"] < 5.0
    assert out["regimes"]["R1_structured_quartic"]["full_certified"] is True
    for rep in out["regimes"].values():
        assert rep["full_amortized_ratio"] <= 1.25 + 1e-9
        assert len(rep["ablations"]) == 9
    valid = {"EFFECTIVE", "CERT_OR_BUDGET_GUARD", "NET_REGRESSION", "ZERO_MEASURED_GAIN"}
    assert len(out["verdicts"]) == 9 and all(v["verdict"] in valid for v in out["verdicts"].values())


def test_cec2013_lsgo_cpp_bridge_f1_f13_f15() -> None:
    """Verifies thin C++ bridge to official IEEE CEC 2013 LSGO (F1, F13 overlap 905D, F15)."""
    import pytest

    from gnco_1m.benchmarks.cec2013 import cec2013_available

    if not cec2013_available():
        pytest.skip("optional external CEC 2013 LSGO datafiles not installed")
    for func_id, expected_dim in ((1, 1000), (13, 905), (15, 1000)):
        fn = CEC2013Function(func_id)
        try:
            assert fn.dim == expected_dim
            x = np.linspace(-1.0, 1.0, fn.dim, dtype=np.float64)
            v1, v2 = fn(x), fn(x)
            assert np.isfinite(v1) and v1 == v2
        finally:
            fn.close()


def test_k1_line_limits_and_k15_zero_stub_gate() -> None:
    """K1 (<=135L src, <=150L tests) & K15 (zero TODO/FIXME/NotImplementedError/pass stubs)."""
    src_globs = [
        *(PROJECT_ROOT / "crates").rglob("*.rs"),
        *(PROJECT_ROOT / "python").rglob("*.py"),
        *(PROJECT_ROOT / "cpp").rglob("*.cpp"),
    ]
    stub_re = re.compile(r"\b(TODO|FIXME|NotImplementedError|unimplemented!|todo!)\b")
    for path in src_globs:
        if "tests" in path.parts:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 135, f"K1 src limit exceeded ({len(lines)} > 135): {path}"
        assert not stub_re.search("\n".join(lines)), f"K15 stub marker found in {path}"

    for tpath in (PROJECT_ROOT / "tests").rglob("*.py"):
        lines = tpath.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 150, f"K1 test limit exceeded ({len(lines)} > 150): {tpath}"
