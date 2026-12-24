"""Unit tests for Physarum pruning, NIS-Joseph variance & Lattice Gauge Subspace SPSA."""

from __future__ import annotations

import math

import numpy as np

from gnco_1m.adapters.scipy_dlpack import gnco1m_minimize
from gnco_1m.spsa_subspace import (
    SubspaceSpsaController,
    nis_joseph_variance_update,
    physarum_conductance_mask,
)


def test_physarum_conductance_mask_sparse_1000d_and_scale_invariance() -> None:
    """Physarum isolates sparse 1000D signal cleanly, is scale-invariant & NaN-safe."""
    rng = np.random.default_rng(501)
    g = np.abs(rng.normal(0.0, 0.01, size=1000))
    active_idx = np.arange(20)
    g[active_idx] = 5.0 + np.abs(rng.normal(0.0, 0.5, size=20))

    mask = physarum_conductance_mask(g, iters=4)
    assert mask.shape == (1000,) and mask.dtype == np.bool_
    assert bool(np.all(mask[active_idx]))
    assert int(np.sum(mask)) <= 40

    # Strict scale invariance across 12 orders of magnitude
    assert bool(np.array_equal(mask, physarum_conductance_mask(g * 1e6, iters=4)))
    assert bool(np.array_equal(mask, physarum_conductance_mask(g * 1e-6, iters=4)))

    # Zero & NaN safety
    assert bool(np.all(physarum_conductance_mask(np.zeros(16))))
    bad = np.array([float("nan"), 0.0, 3.0, float("inf")])
    m_bad = physarum_conductance_mask(bad)
    assert bool(m_bad[2]) and int(np.sum(m_bad)) >= 1


def test_nis_joseph_variance_update_extreme_outlier_positivity() -> None:
    """NIS-Joseph stays strictly positive & finite under 1e6 outlier and dampens Kalman gain."""
    p_nom, k_nom = nis_joseph_variance_update(1.0, 1.0, innov=0.5, gamma=1.0)
    p_out, k_out = nis_joseph_variance_update(1.0, 1.0, innov=1e6, gamma=1.0)
    assert math.isfinite(p_nom) and p_nom > 0.0 and 0.0 < k_nom < 1.0
    assert math.isfinite(p_out) and p_out > 0.0 and 0.0 < k_out < k_nom

    p_tiny, k_tiny = nis_joseph_variance_update(1e-12, 1e-12, innov=1e6, gamma=2.0)
    assert math.isfinite(p_tiny) and p_tiny > 0.0 and 0.0 < k_tiny < 1.0
    # Extreme innov=1e200 & NaN p_var/r_obs must never raise OverflowError and remain strictly positive
    p_huge, k_huge = nis_joseph_variance_update(1.0, 1.0, innov=1e200, gamma=1.0)
    assert math.isfinite(p_huge) and p_huge > 0.0 and 0.0 < k_huge < 1.0
    p_nan, k_nan = nis_joseph_variance_update(float("nan"), float("inf"), innov=1e200, gamma=1.0)
    assert math.isfinite(p_nan) and p_nan > 0.0 and 0.0 < k_nan < 1.0


def test_subspace_spsa_variance_reduction_and_lattice_gauge_wakeup() -> None:
    """SubspaceSpsaController cuts variance on sparse 200D quadratic & wakes dormant coords at step 8."""
    d = 200
    weights = np.zeros(d, dtype=np.float64)
    weights[:10] = 10.0

    def quad(x: np.ndarray) -> float:
        return 0.5 * float(np.sum(weights * (x * x)))

    x_pt = np.ones(d, dtype=np.float64)
    true_g = weights * x_pt

    # After initial discovery (steps 8..40), masked subspace SPSA has drastically lower variance!
    ctrl = SubspaceSpsaController(d, seed=502, probe_period=8)
    rng_iso = np.random.default_rng(502 ^ 0x9E3779B9)
    h = 1e-5
    sub_errs, iso_errs = [], []
    for _ in range(40):
        g_sub = ctrl.estimate_grad(quad, x_pt, h=h)
        delta = rng_iso.choice(np.array([-1.0, 1.0]), size=d)
        g_iso = ((quad(x_pt + h * delta) - quad(x_pt - h * delta)) / (2.0 * h)) * delta
        sub_errs.append(float(np.linalg.norm(g_sub - true_g) ** 2))
        iso_errs.append(float(np.linalg.norm(g_iso - true_g) ** 2))

    assert float(np.mean(sub_errs[8:])) < 0.5 * float(np.mean(iso_errs[8:]))
    assert int(np.sum(ctrl.active_mask)) < 120

    # Lattice Gauge wakeup: activate a dormant coordinate (idx=150) & verify periodic full probes wake it.
    ctrl2 = SubspaceSpsaController(d, seed=503, probe_period=8)
    for _ in range(16):
        ctrl2.estimate_grad(quad, x_pt, h=h)
    dormant_idx = next(i for i in range(10, d) if not bool(ctrl2.active_mask[i]))

    weights_wake = weights.copy()
    weights_wake[dormant_idx] = 80.0

    def quad_wake(x: np.ndarray) -> float:
        return 0.5 * float(np.sum(weights_wake * (x * x)))

    full_probes = 0
    for _ in range(16):
        if (ctrl2.step_idx % 8) == 0:
            full_probes += 1
        ctrl2.estimate_grad(quad_wake, x_pt, h=h)
    assert full_probes == 2 and bool(ctrl2.active_mask[dormant_idx])

    # 50-step steady-state responsiveness: process noise keeps p_var > 0 and alpha > 0.05 (not pinned!)
    ctrl3 = SubspaceSpsaController(d, seed=504, probe_period=8)
    for _ in range(50):
        ctrl3.estimate_grad(quad, x_pt, h=h)
    assert ctrl3.p_var > 0.05 and ctrl3.last_alpha > 0.05


def test_scipy_adapter_subspace_spsa_option() -> None:
    """gnco1m_minimize(..., jac=None, subspace_spsa=True) descends cleanly on sparse quadratic."""
    w = np.zeros(40, dtype=np.float64)
    w[:4] = np.array([4.0, 3.0, 2.0, 1.0])
    x0 = np.full(40, 2.0, dtype=np.float64)
    f0 = 0.5 * float(np.sum(w * x0 * x0))
    res = gnco1m_minimize(
        lambda x: 0.5 * float(np.sum(w * x * x)), x0, jac=None, max_evals=120, seed=42, subspace_spsa=True,
    )
    assert res.success and float(res.fun) < f0
