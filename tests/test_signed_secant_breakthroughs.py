"""falsifiable tests: Upgrades 1..6 (SignedSecant, Zhang-Hager, Portfolio, SharedJet, FFI)."""

from __future__ import annotations

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m.anharmonic_jet import compute_shared_jet
from gnco_1m.contracts import OptimizerConfig, OracleBudget
from gnco_1m.escape_dispatch import dispatch_nonlocal_escape
from gnco_1m.portfolio_alloc import PortfolioAllocator


def test_upgrade1_and_2_signed_secant_ill_cond_and_zhang_hager_cases() -> None:
    """Upgrade 1+2: SignedSecant solves ill-conditioned quadratic fast; Zhang-Hager 3 cases work."""
    d = 16
    eigs = np.geomspace(1.0, 1e4, d)
    x = np.ones(d, dtype=np.float64)
    eng = native.PyCoreEngine(x, 0.2, 53, True, True, True, True, True)
    f0 = float(0.5 * np.sum(eigs * x * x))
    f_best = f0
    for _ in range(40):
        f_val = float(0.5 * np.sum(eigs * x * x))
        f_best = min(f_best, f_val)
        x = eng.tell_and_step(f_val, eigs * x, 1)[0]
    assert f_best < 1e-3 * f0

    # Zhang-Hager Case 1 (recharge B_t), Case 2 (kinetic shell beta < 1), Case 3 (reject omega > 0)
    led = native.PyEnergyLedger(0.0, 10.0)
    led.shifted_potential(10.0)
    e0, acc0, b0, o0 = led.reconcile_zhang_hager(10.0, 0.0, 0.0, 5.0, d, 0.5, 0.5)
    assert not acc0 and o0 > 0.0 and b0 == 0.0 and e0 == 10.0

    led2 = native.PyEnergyLedger(20.0, 0.0)
    e1, acc1, b1, o1 = led2.reconcile_zhang_hager(4.0, 2.0, 4.0, 10.0, d, 0.2, 0.5)
    assert acc1 and b1 == 1.0 and o1 == 0.0 and led2.reservoir() > 0.0 and e1 < 20.0
    _, acc2, b2, o2 = led2.reconcile_zhang_hager(e1 - 1.0, 5.0, 20.0, 10.0, d, 0.2, 0.5)
    assert acc2 and 0.0 < b2 < 1.0 and o2 == 0.0


def test_upgrade3_quantum_atomic_portfolio_and_zero_budget_overrun() -> None:
    """Upgrade 3: Phase I floor prevents Gap 5 starvation; min_tier_cost scales; 0 budget overruns."""
    acc = native.PyCreditAccumulator(0.25, 32.0)
    assert acc.min_tier_cost(1) >= 2 and acc.min_tier_cost(2) >= acc.min_tier_cost(1)

    alloc = PortfolioAllocator()
    plan = alloc.plan([2, 3, 4, 5], (0.5,) * 10, 14, {2: 5, 3: 4, 4: 2, 5: 2}, {2: 12, 3: 25, 4: 15, 5: 2})
    arms = {a for a, _, _ in plan}
    assert 5 in arms and sum(q_max for _, _, q_max in plan) <= 14

    def eval_fn(z: np.ndarray) -> float: return float(np.sum(z * z))
    def grad_fn(z: np.ndarray) -> np.ndarray: return 2.0 * z
    budget = OracleBudget(max_evals=7)
    x0 = np.ones(4, dtype=np.float64)
    _, _, _, spent, _ = dispatch_nonlocal_escape(
        eval_fn, grad_fn, None, None, x0, 4.0, 2.0 * x0, [x0 / 2.0],
        (0.2, 0.3, 0.3, 0.1, 0.1), (0.5,) * 10, 1.0, budget, 7, OptimizerConfig(max_evals=7), 1, alloc,
    )
    assert spent <= 7 and budget.total_evals <= 7


def test_upgrade4_shared_anharmonic_jet_all_modes_exact_on_quartic() -> None:
    """Upgrade 4: Modes 1 (3 HVPs), 2 (2 evals w/ CR), 3 (4 grads) recover exact (lam, tau3, k4)."""
    # f(x) = 1.5*x0^2 + (2.0/6)*x0^3 + (3.0/24)*x0^4  -> at x=0: lam=3.0, tau3=2.0, k4=3.0
    x0 = np.array([0.0, 0.0], dtype=np.float64)
    v = np.array([1.0, 0.0], dtype=np.float64)
    g0 = np.array([0.0, 0.0], dtype=np.float64)

    def grad_fn(z: np.ndarray) -> np.ndarray:
        return np.array([3.0 * z[0] + z[0] ** 2 + 0.5 * (z[0] ** 3), 2.0 * z[1]], dtype=np.float64)
    def hvp_fn(z: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.array([(3.0 + 2.0 * z[0] + 1.5 * (z[0] ** 2)) * d[0], 2.0 * d[1]], dtype=np.float64)
    def cgrad_fn(z: np.ndarray) -> np.ndarray:
        return np.array([3.0 * z[0] + z[0] ** 2 + 0.5 * (z[0] ** 3), 2.0 * z[1]], dtype=np.complex128)

    j1 = compute_shared_jet(x0, g0, v, hvp_fn, grad_fn, None, True, lambda: 10)
    j2 = compute_shared_jet(x0, g0, v, hvp_fn, grad_fn, cgrad_fn, True, lambda: 10)
    j3 = compute_shared_jet(x0, g0, v, hvp_fn, grad_fn, None, False, lambda: 10)
    j3b = compute_shared_jet(x0, g0, v, hvp_fn, grad_fn, None, False, lambda: 2)
    assert j1 is not None and j1.evals_used == 3 and abs(j1.lam1 - 3.0) < 1e-6
    assert abs(j1.tau3 - 2.0) < 1e-4 and abs(j1.kappa4 - 3.0) < 1e-2
    assert j2 is not None and j2.evals_used == 2 and j2.cr_valid
    assert abs(j2.tau3 - 2.0) < 1e-4 and abs(j2.kappa4 - 3.0) < 1e-2
    assert j3 is not None and j3.evals_used == 4 and abs(j3.lam1 - 3.0) < 1e-6
    assert abs(j3.tau3 - 2.0) < 1e-4 and abs(j3.kappa4 - 3.0) < 1e-2
    assert j3b is not None and j3b.evals_used == 2 and abs(j3b.lam1 - 3.0) < 1e-5 and abs(j3b.tau3 - 2.0) < 1e-3


def test_upgrade6_1cocycle_fref_and_all_10_ffi_finite_guards() -> None:
    """Upgrade 6: 1-cocycle f_ref shift preserves E_t + f_ref; all 10 FFI scalars reject NaN/Inf."""
    led = native.PyEnergyLedger(5.0, 100.0)
    assert led.shifted_potential(80.0) == 0.0 and led.f_ref() == 80.0
    e_after, ok = led.reconcile(20.0)
    assert ok and abs((e_after + led.f_ref()) - 105.0) < 1e-12

    v = np.array([1.0, 0.0], dtype=np.float64)
    cf = native.PyChaosFilter(2, 4)
    with pytest.raises(ValueError):
        cf.apply_deadbeat(v, v, float("nan"), 1.0, 0.5, 0.5, 53)
    with pytest.raises(ValueError):
        led.conformal_step(v, v, float("inf"), 2.0, 0.1)
    with pytest.raises(ValueError):
        native.secant_metrics(v, v, v, v, float("nan"), 0.1, 53)
    acc = native.PyCreditAccumulator(0.1, 10.0)
    with pytest.raises(ValueError):
        acc.try_spend(float("nan"), 1)
    with pytest.raises(ValueError):
        acc.debit_escape(1.0, float("inf"), 0.0)
    sw = native.PyPhaseSwitcher()
    with pytest.raises(ValueError):
        sw.step(0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 4, 4, float("nan"))
    eng = native.PyCoreEngine(v, 0.1, 53, True, True, True, True, True)
    with pytest.raises(ValueError):
        eng.debit_escape(float("nan"), 1.0, 0.5)
    with pytest.raises(ValueError):
        eng.set_swarm_ess(float("inf"), 4)
    with pytest.raises(ValueError):
        native.PyFiberSwarm(v, 2, 4, float("nan"), 1)
    fs = native.PyFiberSwarm(v, 2, 4, 0.5, 1)
    with pytest.raises(ValueError):
        fs.set_base(v, float("inf"))
