"""Unified GNCO-1M orchestrator wiring zero-copy tell_and_step_into, lazy escape_basis & SF polish."""

from __future__ import annotations

import math
import time
import tracemalloc
from collections.abc import Callable

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m import contracts as ct
from gnco_1m.contracts import FloatArray, OptimizationResult, OptimizerConfig
from gnco_1m.escape_dispatch import dispatch_nonlocal_escape
from gnco_1m.portfolio_alloc import PortfolioAllocator


class GNCO1M:
    """O(d)-memory deterministic global non-convex optimizer wiring all 9 mathematical puzzles."""

    def __init__(self, config: OptimizerConfig | None = None) -> None:
        self.config = config or OptimizerConfig()

    def minimize(
        self, fun_and_grad: Callable[[FloatArray], tuple[float, FloatArray]], x0: FloatArray,
        hvp_fn: Callable[[FloatArray, FloatArray], FloatArray] | None = None,
        eval_only_fn: Callable[[FloatArray], float] | None = None,
        complex_grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        cert_quad_quartic: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        cert_spectral: tuple[FloatArray, FloatArray, FloatArray, float, float, float, float] | None = None,
        block_shapes: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
    ) -> OptimizationResult:
        x_init = ct.validate_vector(x0, name="x0")
        d, cfg, ab = x_init.shape[0], self.config, self.config.ablation
        budget, hvp_cost = ct.OracleBudget(max_evals=cfg.max_evals), (1 if hvp_fn is not None else 2)
        reserve_sf = 1 if (ab.phase_switcher and cfg.max_evals >= 4) else 0
        esc_fg: list[tuple[FloatArray, float, FloatArray]] = []
        def eval_fn(z: FloatArray) -> float:
            return float(eval_only_fn(z)) if eval_only_fn is not None else float(fun_and_grad(z)[0])
        def grad_fn(z: FloatArray) -> FloatArray:
            return ct.validate_vector(fun_and_grad(z)[1], expected_dim=d, name="grad")
        def fg_tracked(z: FloatArray) -> tuple[float, FloatArray]:
            fr, gr = fun_and_grad(z)
            fv, ga = float(fr), np.ascontiguousarray(gr, dtype=np.float64)
            ok = math.isfinite(fv) and ga.shape == (d,) and bool(np.all(np.isfinite(ga)))
            if ok and (not esc_fg or fv < esc_fg[0][1]):
                esc_fg[:] = [(z.copy(), fv, ga.copy())]
            return fr, gr
        tracemalloc.start()
        t_start, perf = time.perf_counter(), time.perf_counter
        deadline = None if cfg.wall_clock_cap_s is None else (t_start + max(cfg.wall_clock_cap_s, 1e-4))
        engine = native.PyCoreEngine(
            x_init, cfg.eps_overhead, cfg.mantissa_bits, ab.chaos_filter, ab.energy_ledger, ab.phase_switcher,
            ab.credit_amortizer, ab.autodetector, list(block_shapes) if block_shapes else None)
        portfolio, diags, step_into = PortfolioAllocator(), [], engine.tell_and_step_into
        x_curr, x_next_buf = x_init.copy(), np.empty(d, dtype=np.float64)
        best_x, best_f, best_gnorm, best_g = x_init.copy(), float("inf"), float("inf"), None
        step_idx, max_basis, skip_cred = 0, min(cfg.subspace_rank, 4), 0
        has_esc = ab.mountain_pass or ab.structured_lift or ab.wfr_dpp or ab.chaos_filter
        while budget.remaining > reserve_sf and (deadline is None or perf() < deadline):
            step_idx += 1
            budget.charge(func=1)
            try:
                f_raw, g_raw = fun_and_grad(x_curr)
            except ValueError:
                break
            if not math.isfinite(f_val := float(f_raw)):
                break
            g_ok = isinstance(g_raw, np.ndarray) and g_raw.dtype == np.float64 and g_raw.shape == (d,)
            g_vec = g_raw if (g_ok and g_raw.flags.c_contiguous) else np.ascontiguousarray(g_raw, dtype=np.float64)
            if g_vec.ndim != 1 or g_vec.shape[0] != d:
                raise ValueError(f"grad shape {g_vec.shape} != ({d},)")
            if not bool(np.all(np.isfinite(g_vec))):
                if f_val < best_f:
                    np.copyto(best_x, x_curr)
                    best_f, best_g, best_gnorm = f_val, None, float("inf")
                break
            out = step_into(f_val, g_vec, x_next_buf, hvp_cost)
            last_gnorm, lam, chi, frenet, energy, _, pi_t, tau_g, cred, reset, esc_auth = out
            if f_val < best_f or (f_val == best_f and (best_g is None or last_gnorm < best_gnorm)):
                np.copyto(best_x, x_curr)
                best_f, best_gnorm, best_g = f_val, last_gnorm, g_vec.copy()
            diags.append(
                ct.StepDiagnostics(step_idx, f_val, last_gnorm, lam, chi, frenet, energy, pi_t, tau_g, cred, reset))
            rem_esc = budget.remaining - reserve_sf
            if has_esc and esc_auth and rem_esc >= 2 and (deadline is None or perf() < deadline):
                max_cred = min(engine.max_escape_evals() if ab.credit_amortizer else min(rem_esc, 28), rem_esc)
                if max_cred >= 2 and max_cred > skip_cred:
                    basis_q = engine.escape_basis(max_basis)
                    esc_fg.clear()
                    ex, ef, improved, spent_e, ess_f = dispatch_nonlocal_escape(
                        eval_fn, grad_fn, hvp_fn, complex_grad_fn, best_x, best_f,
                        best_g if best_g is not None else g_vec, basis_q, pi_t, tuple(engine.last_routing()),
                        lam, budget, max_cred, cfg, step_idx, portfolio, fg_fn=fg_tracked)
                    engine.set_swarm_ess(ess_f, cfg.swarm_particles)
                    if spent_e > 0:
                        engine.debit_escape(float(spent_e), best_f, ef)
                    skip_cred = 0 if spent_e > 0 else max_cred
                    if improved:
                        best_x, best_f = ex.copy(), ef
                        hit = bool(esc_fg and esc_fg[0][1] == ef and np.array_equal(esc_fg[0][0], ex))
                        best_g = esc_fg[0][2] if hit else None
                        best_gnorm = float(np.linalg.norm(best_g)) if best_g is not None else float("inf")
                        engine.accept_escape(best_x, best_f)
                        np.copyto(x_curr, best_x)
                        continue
            x_curr, x_next_buf = x_next_buf, x_curr
        if budget.remaining >= 1 and ab.phase_switcher and (deadline is None or perf() < deadline):
            x_sf = engine.schedule_free_avg()
            budget.charge(func=1)
            try:
                f_sf = eval_fn(x_sf)
            except ValueError:
                f_sf = float("inf")
            if np.isfinite(f_sf) and f_sf < best_f:
                best_x, best_f, best_g, best_gnorm = x_sf.copy(), f_sf, None, float("inf")
        u = native.u_mach_for_bits(cfg.mantissa_bits)
        if ab.dual_cert and cert_quad_quartic is not None and math.isfinite(best_f):
            lb, gap, fp_m, cert = native.gauge_dual_certificate(*cert_quad_quartic, best_f, cfg.mantissa_bits)
            if cert_spectral is not None and math.isfinite(best_gnorm):
                spec_eig = max(native.sdd_temple_kato_bound(*cert_spectral))
                if np.isfinite(spec_eig) and spec_eig > u:
                    lb = native.tropical_charts_bound([lb, best_f - 0.5 * (best_gnorm**2) / spec_eig - fp_m])
                    gap, cert = max(0.0, best_f - lb), bool(np.isfinite(lb) and lb <= best_f + fp_m)
            certificate = ct.DualCertificate(lb, best_f, gap, fp_m, cert)
        else:
            fp_d = 4.0 * u * max(abs(best_f) if math.isfinite(best_f) else 1.0, u)
            certificate = ct.DualCertificate(float("-inf"), best_f, float("inf"), fp_d, False)
        wall, peak_bytes = perf() - t_start, tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return OptimizationResult(
            best_x, best_f, best_gnorm, budget.total_evals, wall, int(peak_bytes), certificate, tuple(diags),
            cfg.seed, max(ct.process_rss_bytes(), int(peak_bytes)), engine.amortized_ratio(), "cpu")
