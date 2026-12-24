"""Non-local escape dispatcher: Quantum-Atomic Portfolio + Shared Jet + Tunneling."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.anharmonic_jet import compute_shared_jet, jet_min_cost
from gnco_1m.contracts import FloatArray, OptimizerConfig, OracleBudget
from gnco_1m.escape_probes import run_gap2_mountain_pass, run_gap3_lift_and_hjb, run_gap5_cardano_real
from gnco_1m.escape_swarm import run_gap4_swarm_escape
from gnco_1m.mountain_pass import make_fd_hvp
from gnco_1m.portfolio_alloc import PortfolioAllocator, _ArmBudgetExhausted


def dispatch_nonlocal_escape(
    eval_fn: Callable[[FloatArray], float], grad_fn: Callable[[FloatArray], FloatArray],
    hvp_fn: Callable[[FloatArray, FloatArray], FloatArray] | None,
    complex_grad_fn: Callable[[np.ndarray], np.ndarray] | None,
    x_curr: FloatArray, f_curr: float, grad_curr: FloatArray, basis_q: list[FloatArray],
    phase_weights: tuple[float, float, float, float, float], routing_weights: tuple[float, ...],
    rayleigh_lambda: float, budget: OracleBudget, max_credit_evals: int, config: OptimizerConfig,
    step_idx: int, portfolio: PortfolioAllocator | None = None,
    fg_fn: Callable[[FloatArray], tuple[float, FloatArray]] | None = None,
) -> tuple[FloatArray, float, bool, int, float]:
    """Executes portfolio-scheduled escapes with shared jet, tunneling & zero overruns."""
    cap = min(budget.remaining, max_credit_evals)
    if cap < 2:
        return x_curr, f_curr, False, 0, 1.0
    d, ab, alloc = x_curr.shape[0], config.ablation, (portfolio or PortfolioAllocator())
    best_x, best_f, spent, arm_limit, ess_fraction = x_curr, f_curr, [0], [cap], 1.0
    hvp_cost, nan_vec = (1 if hvp_fn is not None else 2), np.full(d, np.nan, dtype=np.float64)
    g_rem: Callable[[], int] = lambda: min(cap - spent[0], budget.remaining)  # noqa: E731
    a_rem: Callable[[], int] = lambda: min(arm_limit[0] - spent[0], g_rem())  # noqa: E731
    def _tick(kind: str) -> None:
        if a_rem() <= 0:
            raise _ArmBudgetExhausted()
        budget.charge(**{kind: 1})
        spent[0] += 1
    def _safe_vec(arr: Any) -> FloatArray:
        ga = np.ascontiguousarray(arr, dtype=np.float64)
        return ga if (ga.shape == (d,) and bool(np.all(np.isfinite(ga)))) else nan_vec
    def _guarded_vec(kind: str, fn: Callable[[], Any]) -> FloatArray:
        _tick(kind)
        try:
            return _safe_vec(fn())
        except ValueError:
            return nan_vec
    def metered_eval(z: FloatArray) -> float:
        _tick("func")
        try:
            return val if np.isfinite(val := float(eval_fn(z))) else float("inf")
        except ValueError:
            return float("inf")
    def metered_grad(z: FloatArray) -> FloatArray:
        return _guarded_vec("grad", lambda: grad_fn(z))
    def metered_fg(z: FloatArray) -> tuple[float, FloatArray]:
        if fg_fn is None:
            return metered_eval(z), metered_grad(z)
        _tick("func")
        try:
            fr, gr = fg_fn(z)
            fv, ga = float(fr), _safe_vec(gr)
            return (fv, ga) if (np.isfinite(fv) and bool(np.all(np.isfinite(ga)))) else (float("inf"), nan_vec)
        except ValueError:
            return float("inf"), nan_vec
    def _mcgrad(z: np.ndarray) -> np.ndarray:
        _tick("grad")
        assert complex_grad_fn is not None
        return complex_grad_fn(z)
    metered_cgrad = _mcgrad if complex_grad_fn is not None else None
    metered_hvp = (
        (lambda z, v: _guarded_vec("hvp", lambda: hvp_fn(z, v))) if hvp_fn is not None
        else make_fd_hvp(metered_grad, config.mantissa_bits)
    )
    g_nrm, u_v = float(np.linalg.norm(grad_curr)), math.sqrt(native.u_mach_for_bits(config.mantissa_bits))
    need_rng = (not basis_q) and (g_nrm <= u_v)
    rv = np.random.default_rng(config.seed + step_idx).standard_normal(d) if need_rng else grad_curr
    v0 = basis_q[-1] if basis_q else np.ascontiguousarray(rv / max(float(np.linalg.norm(rv)), 1e-12), dtype=np.float64)
    min_c, max_c = {2: 4, 3: 4, 4: 4, 5: 2}, {2: 2 + 3 * (1 + 2 * hvp_cost), 3: 7, 4: config.swarm_particles + 9, 5: 2}
    stalled = phase_weights[1] + phase_weights[2] + phase_weights[3] > 0.1 or rayleigh_lambda <= 0.0
    wfr_stagnant = ab.wfr_dpp and phase_weights[0] < 0.5
    flags = ((2, ab.mountain_pass and stalled), (3, ab.structured_lift), (4, wfr_stagnant), (5, ab.chaos_filter))
    elig = [a for a, ok in flags if ok]
    jet, jet_arms = None, [a for a in elig if a in (2, 3, 5)]
    if jet_arms:
        min_after = min(min_c[a] for a in jet_arms)
        avail_j = g_rem() - min_after
        c_jet = jet_min_cost(hvp_fn is not None, complex_grad_fn is not None, avail_j)
        if g_rem() >= c_jet + min_after:
            arm_limit[0] = spent[0] + (4 if (hvp_fn and complex_grad_fn and avail_j >= 4) else c_jet)
            with suppress(_ArmBudgetExhausted, ValueError):
                jet = compute_shared_jet(
                    best_x, grad_curr, v0, metered_hvp, metered_grad, metered_cgrad,
                    hvp_fn is not None, a_rem, config.mantissa_bits,
                )
    if jet is None:
        elig = [a for a in elig if a == 4]
    plan = alloc.plan(elig, routing_weights, g_rem(), min_c, max_c)
    for idx, (arm, _, q_max) in enumerate(plan):
        live_b = min(q_max, max(0, g_rem() - sum(f_q for _, f_q, _ in plan[idx + 1 :])))
        if live_b < min_c[arm]:
            continue
        start_s, f_before, arm_limit[0] = spent[0], best_f, spent[0] + live_b
        with suppress(_ArmBudgetExhausted):
            if arm == 2 and jet is not None:
                best_x, best_f = run_gap2_mountain_pass(
                    metered_eval, metered_grad, metered_hvp, jet, best_x, best_f, grad_curr, alloc.mp_deflate,
                    a_rem, hvp_cost, config.mantissa_bits)
            elif arm == 3 and jet is not None:
                best_x, best_f = run_gap3_lift_and_hjb(metered_eval, jet, best_x, best_f, grad_curr, basis_q, a_rem)
            elif arm == 4:
                best_x, best_f, ess_fraction = run_gap4_swarm_escape(
                    metered_fg, best_x, best_f, grad_curr, basis_q, rayleigh_lambda, a_rem, config, alloc.pulls[4])
            elif arm == 5 and jet is not None:
                best_x, best_f = run_gap5_cardano_real(
                    metered_eval, jet, best_x, best_f, grad_curr, rayleigh_lambda, a_rem, config.mantissa_bits)
        alloc.record_outcome(arm, best_f < f_before, spent[0] - start_s)
        if best_f < f_curr:
            break
    if best_f >= f_curr and wfr_stagnant and g_rem() >= min_c[4]:
        start_s, f_before, arm_limit[0] = spent[0], best_f, spent[0] + g_rem()
        with suppress(_ArmBudgetExhausted):
            best_x, best_f, ess_fraction = run_gap4_swarm_escape(
                metered_fg, best_x, best_f, grad_curr, basis_q, rayleigh_lambda, a_rem, config, alloc.pulls[4])
        alloc.record_outcome(4, best_f < f_before, spent[0] - start_s)
    return best_x, best_f, best_f < f_curr, spent[0], ess_fraction
