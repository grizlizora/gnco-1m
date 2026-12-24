"""Wave 2 falsifiable oracles (U4): Gaps 5, 6, 7, 8, and 9 exact invariants."""

from __future__ import annotations

import numpy as np

from gnco_1m import _gnco_native as native


def test_gap7_exact_gf_gx_invariance_of_phase_switcher() -> None:
    """Gap 7 Theorem 2: pi_t is identical under f -> a*f + b and x -> s*Q*x + x0."""
    rng = np.random.default_rng(17)
    d = 16
    q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    a_scale, b_shift, s_scale = 37.5, -1234.0, 0.125
    sw1, sw2 = native.PyPhaseSwitcher(), native.PyPhaseSwitcher()
    x_prev = rng.standard_normal(d)
    for t in range(1, 15):
        step = -0.05 * x_prev + 0.01 * np.sin(t + np.arange(d))
        x_curr = x_prev + step
        f_prev = float(0.5 * np.dot(x_prev, x_prev) + 0.1 * np.sum(x_prev**4))
        f_curr = float(0.5 * np.dot(x_curr, x_curr) + 0.1 * np.sum(x_curr**4))
        g_prev, g_curr = x_prev + 0.4 * (x_prev**3), x_curr + 0.4 * (x_curr**3)
        eta = 0.05
        s_tr = s_scale * (q_mat @ step)
        gp_tr, gc_tr = (a_scale / s_scale) * (q_mat @ g_prev), (a_scale / s_scale) * (q_mat @ g_curr)
        m1 = native.secant_metrics(step, g_curr - g_prev, g_prev, g_curr, f_curr - f_prev, eta, 53)
        m2 = native.secant_metrics(
            s_tr, gc_tr - gp_tr, gp_tr, gc_tr, a_scale * (f_curr - f_prev), eta * (s_scale**2) / a_scale, 53
        )
        pi1, r1 = sw1.step(m1[2], 0.8, m1[5], m1[3], m1[7], 0.5, 8, 5, f_curr)
        pi2, r2 = sw2.step(m2[2], 0.8, m2[5], m2[3], m2[7], 0.5, 8, 5, a_scale * f_curr + b_shift)
        assert np.allclose(pi1, pi2, atol=1e-12) and abs(sum(pi1) - 1.0) < 1e-12 and r1 == r2
        x_prev = x_curr


def test_gap8_adversarial_stalling_credit_ceiling() -> None:
    """Gap 8 Theorem: worst-case R(T) <= 1 + eps_target on 100% adversarial stall stream."""
    eps = 0.05
    acc = native.PyCreditAccumulator(eps, 6.0)
    spent_events = 0
    for _ in range(1500):
        acc.tick()
        if acc.try_spend(2.0, 2):
            spent_events += 1
        assert acc.amortized_ratio() <= 1.0 + eps + 1e-12
    assert spent_events > 0


def test_gap5_zero_false_positive_on_80deg_hairpin_and_1step_deadbeat() -> None:
    """Gap 5: tau_t ~ +1 on smooth 80-deg/step hairpin; 1-step deadbeat on chi < -1 EoS."""
    cf = native.PyChaosFilter(4, 10)
    theta = np.deg2rad(80.0)
    taus = []
    for k in range(8):
        step = np.array([np.cos(k * theta), np.sin(k * theta), 0.0, 0.0], dtype=np.float64)
        tau, w_k = cf.update_frenet(step, 53)
        if k >= 2:
            taus.append(tau)
        out_step, is_esc, applied, scale = cf.apply_deadbeat(step, step, 1.0, 3.0, tau, w_k, 53)
        assert not is_esc and not applied and scale == 1.0 and np.allclose(out_step, step)
    assert all(t > 0.999 for t in taus)

    cf_eos = native.PyChaosFilter(2, 10)
    alpha = np.deg2rad(70.0)
    tau_eos, wk_eos = 1.0, 1.0
    for sign in (1.0, -1.0, 1.0):
        tau_eos, wk_eos = cf_eos.update_frenet(np.array([np.cos(alpha), sign * np.sin(alpha)]), 53)
    assert tau_eos < -0.999

    x_eos, lam, eta = np.array([3.0, 0.0]), 3.0, 1.0
    raw_step = -eta * lam * x_eos
    fixed, _, applied, scale = cf_eos.apply_deadbeat(
        raw_step, np.array([1.0, 0.0]), eta, lam, tau_eos, wk_eos, 53
    )
    assert applied and abs(scale - 1.0 / (eta * lam)) < 1e-12
    assert np.allclose(x_eos + np.asarray(fixed), np.zeros(2), atol=1e-12)

    esc_step, is_esc, applied_esc, _ = cf_eos.apply_deadbeat(
        raw_step, np.array([1.0, 0.0]), eta, -2.0, -1.0, wk_eos, 53
    )
    assert is_esc and not applied_esc and np.allclose(esc_step, raw_step)


def test_gap6_closed_ledger_monotonicity_and_zero_limit_cycle() -> None:
    """Gap 6: Real O-B-A leapfrog + 1-cocycle f_ref gauge invariant E_t + f_ref monotonicity."""
    ledger = native.PyEnergyLedger(25.0, 10.0)
    p, c_speed, prev_total = np.zeros(8, dtype=np.float64), 2.0, 25.0 + ledger.f_ref()
    for t in range(25):
        grad = np.full(8, 2.0 * ((-1.0) ** t), dtype=np.float64)
        step, p_new, kin, _ = ledger.conformal_step(p, grad, 0.15, c_speed, 0.05)
        assert float(np.linalg.norm(step)) / 0.15 < c_speed
        pot = ledger.shifted_potential(10.0 - 0.2 * t)
        e_now, accepted = ledger.reconcile(pot + kin)
        total_now = e_now + ledger.f_ref()
        if accepted:
            assert total_now <= prev_total + 1e-12
        prev_total = total_now
        p = np.asarray(p_new, dtype=np.float64)
    # Falsifiable check: when reservoir is exhausted and energy spikes, reconcile MUST reject (not clamp!)
    dry = native.PyEnergyLedger(0.0, 0.0)
    e_spike, accepted_spike = dry.reconcile(50.0)
    assert not accepted_spike and abs(e_spike - 50.0) < 1e-12
    assert native.PyEnergyLedger.wfr_dissipation([1.0, 5.0, 2.0], [0.5, 0.25, 0.25], 0.1, 1.0) <= 0.0


def test_gap9_tau_glass_zero_on_ill_conditioned_quadratic_positive_on_rastrigin() -> None:
    """Gap 9: tau_glass == 0 identically on convex quadratic (kappa=1e10), > 0 on Rastrigin."""
    d = 64
    eigs = np.geomspace(1.0, 1e10, d)
    rng = np.random.default_rng(9)
    x0 = rng.standard_normal(d) * 1e-2
    s = -1e-6 * rng.standard_normal(d)
    x1 = x0 + s
    f0, f1 = float(0.5 * np.sum(eigs * x0**2)), float(0.5 * np.sum(eigs * x1**2))
    g0, g1 = eigs * x0, eigs * x1
    tau_q, _ = native.diagnose_spectrum(f0, f1, s, g1 - g0, g0, g1, 1e-10, 1.0, 0.0, 53)
    assert tau_q[3] == 0.0

    rx0 = rng.standard_normal(d) * 0.5
    rs = rng.standard_normal(d) * 0.2
    rx1 = rx0 + rs
    rf0 = float(10.0 * d + np.sum(rx0**2 - 10.0 * np.cos(2.0 * np.pi * rx0)))
    rf1 = float(10.0 * d + np.sum(rx1**2 - 10.0 * np.cos(2.0 * np.pi * rx1)))
    rg0 = 2.0 * rx0 + 20.0 * np.pi * np.sin(2.0 * np.pi * rx0)
    rg1 = 2.0 * rx1 + 20.0 * np.pi * np.sin(2.0 * np.pi * rx1)
    tau_r, weights_r = native.diagnose_spectrum(rf0, rf1, rs, rg1 - rg0, rg0, rg1, 1e-2, 0.0, 0.0, 53)
    assert tau_r[3] > 0.01 and all(0.0 <= w <= 1.0 for w in weights_r)
