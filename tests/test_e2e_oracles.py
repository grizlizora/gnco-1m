"""& #3 End-to-End Falsifiable Oracles (U4) covering all P0, P1, and 7 surgical items."""

from __future__ import annotations

import time

import numpy as np
import pytest

from gnco_1m import GNCO1M, OptimizerConfig
from gnco_1m import _gnco_native as native
from gnco_1m.adapters import gnco1m_optax
from gnco_1m.benchmarks import run_benchmark_suite, shifted_rotated_rosenbrock


def test_p0_e2e_credit_ceiling_tier_escalation_and_gsod_reachability() -> None:
    """P0 #3/#4 + #1: E2E R(T)<=1+eps, zero overrun at budget=10, b_max>=32 Tier 3."""
    prob = shifted_rotated_rosenbrock(16, seed=21)
    for tight in (10, 14, 25):
        res_t = GNCO1M(OptimizerConfig(seed=21, max_evals=tight, eps_overhead=0.10)).minimize(
            prob.fun_and_grad, prob.x0
        )
        assert res_t.evals <= tight and np.isfinite(res_t.fun)

    res = GNCO1M(OptimizerConfig(seed=21, max_evals=160, eps_overhead=0.15)).minimize(prob.fun_and_grad, prob.x0)
    assert res.amortized_ratio <= 1.15 + 1e-9 and res.peak_rss_bytes > 0 and res.backend_used == "cpu"

    # Tier-gated credit reaches >= 22 evals (unblocking G-SOD) without eager 2-eval starvation
    eng = native.PyCoreEngine(np.ones(4), 1.0, 53, True, True, True, True, True)
    for _ in range(3):
        eng.debit_escape(2.0, 10.0, 10.0)  # zero RoC escalates Tier 0 -> 1 -> 2 -> 3
    assert eng.current_tier() == 3
    for _ in range(25):
        eng.tell_and_step(10.0, np.ones(4))
    assert eng.max_escape_evals() >= 22


def test_p0_shift_invariance_and_wall_clock_cap_parity() -> None:
    """P0 #1 + #3: Shift invariance for f < 0 & strict wall_clock_cap_s enforcement."""
    x0 = np.array([2.0, -1.5, 1.0, -2.5], dtype=np.float64)
    cfg = OptimizerConfig(seed=5, max_evals=40)
    r_pos = GNCO1M(cfg).minimize(lambda x: (float(0.5 * np.dot(x, x) + 10.0), x.copy()), x0)
    r_neg = GNCO1M(cfg).minimize(lambda x: (float(0.5 * np.dot(x, x) - 990.0), x.copy()), x0)
    assert np.allclose(r_pos.x, r_neg.x, atol=1e-10)
    assert abs((r_pos.fun - 10.0) - (r_neg.fun + 990.0)) < 1e-10

    def slow_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        time.sleep(0.005)
        return float(0.5 * np.dot(x, x)), x.copy()

    r_cap = GNCO1M(OptimizerConfig(seed=5, max_evals=500, wall_clock_cap_s=0.02)).minimize(slow_fg, x0)
    assert r_cap.evals < 50 and r_cap.wall_seconds < 0.2


def test_p1_directional_snr_fp_active_wk_hairpin_and_finite_guards() -> None:
    """#5 & #6: Directional SNR_FP, active w_k, zero hairpin P4 leak, NaN scalar guards."""
    sw = native.PyPhaseSwitcher()
    for k in range(10):
        pi, _ = sw.step(-5.0, 0.99, 0.5, 0.8, 0.9, 0.8, 8, 8, 10.0 - 0.1 * k)
        assert pi[3] == 0.0

    cf = native.PyChaosFilter(2, 8)
    # Active w_k: even if frenet_tau > 0, w_k == 0.0 (closed loop) triggers deadbeat on chi < -1!
    _, _, applied_loop, _ = cf.apply_deadbeat(
        np.array([-3.0, 0.0]), np.array([1.0, 0.0]), 1.0, 3.0, 0.5, 0.0, 53, 1.0
    )
    assert applied_loop
    # Directional SNR_FP: huge orthogonal step but 1e-18 component along mode_dir -> skipped!
    _, _, applied_fp, _ = cf.apply_deadbeat(
        np.array([1e-18, 100.0]), np.array([1.0, 0.0]), 1.0, 3.0, -1.0, 0.0, 53, 1.0
    )
    assert not applied_fp

    with pytest.raises(ValueError):
        native.PyEnergyLedger.wfr_dissipation([1.0], [1.0], float("nan"), 1.0)
    with pytest.raises(ValueError):
        native.sdd_temple_kato_bound(np.ones(2), np.zeros(2), np.ones(2), float("inf"), 1.0, 0.0, 2.0)

    huge, tiny = np.full(128, 1.0e200), np.full(128, 1.0e-200)
    assert abs(native.pairwise_dot(huge, tiny) - 128.0) < 1e-10


def test_p1_pure_functional_optax_and_spectral_dual_cert_wiring() -> None:
    """#8 + #4: Pure functional Optax + real cert_spectral/tropical wiring."""
    tx = gnco1m_optax(OptimizerConfig(seed=3))
    params, grads = {"w": np.array([1.5, -2.0, 0.5])}, {"w": np.array([0.8, -0.4, 0.2])}
    s0 = tx.init(params)
    u1, s1 = tx.update(grads, s0, params, 3.0)
    u2, s2 = tx.update(grads, s0, params, 3.0)
    assert np.array_equal(u1["w"], u2["w"]) and s1.step == 1 and s2.step == 1 and s0.step == 0

    a, b, c = np.array([2.0, 3.0]), np.array([0.1, -0.2]), np.array([1.0, 1.0])
    spec = (np.array([2.0, 3.0]), np.zeros(2), np.ones(2), 0.0, 2.0, 0.0, 3.0)
    res = GNCO1M(OptimizerConfig(seed=3, max_evals=30)).minimize(
        lambda x: (float(np.sum(0.5 * a * x**2 + b * x + 0.25 * c * x**4)), a * x + b + c * x**3),
        np.array([1.0, -1.0]), cert_quad_quartic=(a, b, c), cert_spectral=spec,
    )
    assert res.certificate.certified and res.certificate.lower_bound <= res.fun + res.certificate.fp_margin


def test_p1_live_cec2013_and_structured_ablation_suite() -> None:
    """#7: Live cec2013 returns F1/F13/F15 when installed; suite='ablation' returns full_certified=True."""
    from gnco_1m.benchmarks.cec2013 import cec2013_available

    if cec2013_available():
        rep = run_benchmark_suite(suite="cec2013", seed=42, device="cpu")
        assert [row["problem"] for row in rep["comparisons"]] == ["cec2013_F1", "cec2013_F13", "cec2013_F15"]

    ab_rep = run_benchmark_suite(suite="ablation", seed=42, device="cpu")
    ab = ab_rep["ablation"]
    assert ab is not None and ab["full_certified"] is True
    r1_ab = ab["regimes"]["R1_structured_quartic"]["ablations"]
    assert r1_ab["without_dual_cert"]["certified"] is False and len(r1_ab) == 9
    assert len(ab["verdicts"]) == 9
