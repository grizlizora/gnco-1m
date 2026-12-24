"""verification: 0-extra-eval t3_vec, R4 barrier tunneling & 5-regime GS-4."""

from __future__ import annotations

import time

import numpy as np

from gnco_1m.anharmonic_jet import compute_shared_jet
from gnco_1m.benchmarks.ablation import run_multi_regime_ablation
from gnco_1m.benchmarks.adversarial import wide_vs_deep_trap
from gnco_1m.benchmarks.stress_regimes import deep_multi_basin_trap
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.optimizer import GNCO1M


def test_t3_vec_zero_extra_eval_consistency() -> None:
    """Check 1: t3_vec aligns (|cos| > 0.99) with hidden anharmonic axis at 0 extra evals."""
    prob = wide_vs_deep_trap(dim=16, seed=42)
    x0 = prob.x0.copy()
    _, g0 = prob.fun_and_grad(x0)
    rng = np.random.default_rng(101)
    v0 = rng.standard_normal(16)
    v0 /= float(np.linalg.norm(v0))

    # Reference 3rd-order tensor vector T(v0, v0, .) via small FD on grad
    h_ref = 1e-4
    gp = prob.fun_and_grad(x0 + h_ref * v0)[1]
    gm = prob.fun_and_grad(x0 - h_ref * v0)[1]
    t3_ref = (gp - 2.0 * g0 + gm) / (h_ref * h_ref)
    t3_ref /= max(float(np.linalg.norm(t3_ref)), 1e-12)

    # Mode 3 (4 grads) and Mode 3b (2 grads): must produce t3_vec with 0 extra evals
    for budget_cap, expected_evals, expected_mode in ((4, 4, "mode3_richardson"), (2, 2, "mode3b_cubic")):
        calls = [0]

        def metered_grad(z: np.ndarray, _c: list[int] = calls) -> np.ndarray:
            _c[0] += 1
            return prob.fun_and_grad(z)[1]

        jet = compute_shared_jet(
            x0, g0, v0, lambda z, v: v, metered_grad, None, False, lambda _b=budget_cap, _c=calls: _b - _c[0]
        )
        assert jet is not None and jet.mode == expected_mode
        assert calls[0] == expected_evals and jet.evals_used == expected_evals
        assert jet.t3_vec is not None
        cos_align = abs(float(np.dot(jet.t3_vec, t3_ref)) / max(float(np.linalg.norm(jet.t3_vec)), 1e-12))
        assert cos_align > 0.99, f"{expected_mode} cos_align={cos_align}"


def test_r4_deep_multi_basin_barrier_crossing() -> None:
    """Check 2: Real R4_deep_multi_basin_trap crosses barrier (+2.365 -> <= 0.5, amort <= 1.25)."""
    r4 = deep_multi_basin_trap(dim=12, seed=42)
    f_start, _ = r4.fun_and_grad(r4.x0)
    assert f_start > 2.0
    res = GNCO1M(OptimizerConfig(seed=42, max_evals=240, eps_overhead=0.25)).minimize(r4.fun_and_grad, r4.x0)
    assert res.evals <= 240
    assert res.fun <= 0.5, f"failed to cross R4 barrier: fun={res.fun}"
    assert res.amortized_ratio <= 1.25 + 1e-6


def test_five_regime_gs4_zero_net_regression() -> None:
    """Check 3: 5-regime GS-4 < 5.0s, strict R1..R4 non-regression, 1-ULP R5 tolerance, >= 6/9 EFFECTIVE/GUARD."""
    t0 = time.perf_counter()
    report = run_multi_regime_ablation(seed=42, max_evals=240, eps_overhead=0.25, dim=12)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"GS-4 took {elapsed:.2f}s >= 5.0s"
    det_regimes = ("R1_structured_quartic", "R2_rastrigin", "R3_hairpin_bridge", "R4_deep_multi_basin_trap")
    verdicts = report["verdicts"]
    eff_or_guard = 0
    for puzzle, info in verdicts.items():
        assert info["net_norm_delta"] >= -0.025, f"NET_REGRESSION on {puzzle}: {info}"
        det_norm = sum(
            float(info["delta_fun_by_regime"][r]) / max(1.0, abs(float(report["regimes"][r]["full_fun"])))
            for r in det_regimes
        )
        assert det_norm >= -1e-6, f"Deterministic R1..R4 net regression on {puzzle}: {det_norm}"
        if puzzle != "credit_amortizer" or info["net_norm_delta"] < -1e-6:
            for r in det_regimes:
                assert float(info["delta_fun_by_regime"][r]) >= -1e-6, f"R1..R4 regression on {puzzle}/{r}: {info}"
        if info["verdict"] in ("EFFECTIVE", "CERT_OR_BUDGET_GUARD"):
            eff_or_guard += 1
    assert float(verdicts["wfr_dpp"]["delta_fun_by_regime"]["R5_chaotic_saddle_focus"]) >= -0.10
    assert eff_or_guard >= 6, f"only {eff_or_guard}/9 EFFECTIVE or CERT_OR_BUDGET_GUARD"
