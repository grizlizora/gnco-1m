"""Gap 2, Gap 3, and Gap 5 real-physics escape probes consuming ONE shared AnharmonicJet."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.anharmonic_jet import AnharmonicJet
from gnco_1m.contracts import FloatArray
from gnco_1m.homotopy_anneal import adaptive_sigma_rate, kibble_zurek_cardano_spawn
from gnco_1m.mountain_pass import citardauq_barrier_predictor
from gnco_1m.mountain_pass_gad import shrinking_dimer_gad_ep2
from gnco_1m.mountain_pass_tunnel import tunnel_mountain_pass


def run_gap2_mountain_pass(
    metered_eval: Callable[[FloatArray], float], metered_grad: Callable[[FloatArray], FloatArray],
    metered_hvp: Callable[[FloatArray, FloatArray], FloatArray], jet: AnharmonicJet, x_curr: FloatArray,
    f_curr: float, grad_curr: FloatArray, deflate_dirs: list[FloatArray], rem_fn: Callable[[], int],
    hvp_cost: int, mantissa_bits: int = 53,
) -> tuple[FloatArray, float]:
    """Gap 2: Deflated cubic-tensor Mountain Pass + 3-eval 1D quartic tunneling + GAD-EP2 fallback."""
    best_x, best_f, v_dir, escaped = tunnel_mountain_pass(
        metered_eval, metered_grad, jet, x_curr, f_curr, grad_curr, deflate_dirs, rem_fn, mantissa_bits
    )
    if escaped:
        return best_x, best_f
    step_cost = 1 + 2 * hvp_cost
    if rem_fn() < step_cost + 2:
        return best_x, best_f
    pred = citardauq_barrier_predictor(jet.lam1, jet.tau3, jet.kappa4)
    if pred.is_convex_dead_end and jet.lam1 > 0.0:
        return best_x, best_f
    max_gad = min(3, max(0, (rem_fn() - 2) // step_cost))
    if max_gad < 1:
        return best_x, best_f
    s_res = shrinking_dimer_gad_ep2(metered_grad, metered_hvp, x_curr, v_dir, max_steps=max_gad)
    for sign in (1.0, -1.0):
        if rem_fn() <= 0:
            break
        cand = np.ascontiguousarray(s_res.x_saddle + sign * 0.5 * s_res.escape_direction, dtype=np.float64)
        if (fc := metered_eval(cand)) < best_f:
            best_x, best_f = cand, fc
    return best_x, best_f


def run_gap3_lift_and_hjb(
    metered_eval: Callable[[FloatArray], float], jet: AnharmonicJet, x_curr: FloatArray,
    f_curr: float, grad_curr: FloatArray, basis_q: list[FloatArray], rem_fn: Callable[[], int],
) -> tuple[FloatArray, float]:
    """Gap 3 (): Shared-jet 3rd-order tensor lift (-t3_vec) + golden stencil & parabolic tunnel."""
    _ = (grad_curr, basis_q)
    u = native.u_mach_for_bits(53)
    if jet.t3_vec is None or rem_fn() < 3:
        return x_curr, f_curr
    t3_nrm = float(np.linalg.norm(jet.t3_vec))
    if t3_nrm <= u or not (math.isfinite(t3_nrm) and math.isfinite(jet.lam1) and math.isfinite(jet.kappa4)):
        return x_curr, f_curr
    u3, s_x = np.ascontiguousarray(-jet.t3_vec / t3_nrm, dtype=np.float64), max(1.0, float(np.linalg.norm(x_curr)))
    l_anh = math.sqrt(12.0 * abs(jet.lam1) / max(abs(jet.kappa4), u))
    l_cub = 2.0 * abs(jet.lam1) / max(t3_nrm, u)
    l0 = max(min(max(l_anh, 0.5 * min(l_cub, s_x)), s_x), (u**0.25) * s_x)
    if not math.isfinite(l0) or l0 <= 0.0:
        return x_curr, f_curr
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    bracket: list[tuple[float, float]] = []
    for t_val in (l0 / (phi * phi), l0 / phi, l0):
        if rem_fn() <= 0:
            break
        cand = np.ascontiguousarray(x_curr + t_val * u3, dtype=np.float64)
        fc = metered_eval(cand)
        bracket.append((t_val, fc))
        if fc < f_curr:
            return cand, fc
    for _ in range(4):
        if rem_fn() <= 0 or len(bracket) < 3:
            break
        bracket.sort(key=lambda pair: pair[0])
        (t0, f0_b), (t1, f1_b), (t2, f2_b) = bracket[0], bracket[1], bracket[2]
        if f1_b <= f0_b and f1_b <= f2_b:
            num = ((t1 - t0) ** 2) * (f1_b - f2_b) - ((t1 - t2) ** 2) * (f1_b - f0_b)
            den = 2.0 * ((t1 - t0) * (f1_b - f2_b) - (t1 - t2) * (f1_b - f0_b))
            t_new = (t1 - num / den) if (abs(den) > u and math.isfinite(num / den)) else (0.5 * (t0 + t2))
            if not (t0 + u < t_new < t2 - u):
                t_new = 0.5 * (t0 + t1) if (t1 - t0) >= (t2 - t1) else 0.5 * (t1 + t2)
            cand = np.ascontiguousarray(x_curr + t_new * u3, dtype=np.float64)
            if (fc := metered_eval(cand)) < f_curr:
                return cand, fc
            pts = sorted([(t0, f0_b), (t1, f1_b), (t2, f2_b), (t_new, fc)], key=lambda p: p[0])
            lo = max(0, min(min(range(len(pts)), key=lambda i: pts[i][1]) - 1, len(pts) - 3))
            bracket = pts[lo : lo + 3]
        else:
            # Uphill climb (f0 < f1 <= f2) or descending past crest (f0 < f2 < f1): expand past t2!
            expand = math.isfinite(f2_b) and ((f2_b < f0_b) or (f0_b < f1_b <= f2_b) or (f0_b < f2_b < f1_b))
            t_new = (t2 * phi) if expand else (t0 / phi)
            cand = np.ascontiguousarray(x_curr + t_new * u3, dtype=np.float64)
            if (fc := metered_eval(cand)) < f_curr:
                return cand, fc
            bracket = [(t1, f1_b), (t2, f2_b), (t_new, fc)] if expand else [(t_new, fc), (t0, f0_b), (t1, f1_b)]
    return x_curr, f_curr


def run_gap5_cardano_real(
    metered_eval: Callable[[FloatArray], float], jet: AnharmonicJet, x_curr: FloatArray, f_curr: float,
    grad_curr: FloatArray, rayleigh_lambda: float, rem_fn: Callable[[], int], mantissa_bits: int,
) -> tuple[FloatArray, float]:
    """Gap 5: Shared-jet scale-invariant Ginzburg number Gi(sigma) -> Cardano fold spawn (2 evals)."""
    _ = rayleigh_lambda
    best_x, best_f = x_curr, f_curr
    if rem_fn() < 2:
        return best_x, best_f
    u, lam1, tau3, k4 = native.u_mach_for_bits(mantissa_bits), jet.lam1, jet.tau3, jet.kappa4
    if not (math.isfinite(lam1) and math.isfinite(tau3) and math.isfinite(k4)):
        return best_x, best_f
    g1, s_x = float(native.pairwise_dot(grad_curr, jet.v_unit)), max(1.0, float(np.linalg.norm(x_curr)))
    sigma_anh = math.sqrt(2.0 * abs(lam1) / max(abs(k4), u)) if abs(k4) > u else 0.0
    sigma = max(min(sigma_anh, s_x), float(np.linalg.norm(x_curr)) / math.sqrt(max(x_curr.shape[0], 1)), u)
    u_curv = (u**0.5) * max(abs(lam1), float(np.linalg.norm(grad_curr)) / s_x, 1.0)
    gi = (tau3 * tau3 * sigma * sigma + abs(k4) * abs(g1) * sigma) / max(lam1 * lam1, u_curv * u_curv)
    if not (math.isfinite(sigma) and math.isfinite(gi)):
        return best_x, best_f
    rate = adaptive_sigma_rate(
        sigma=sigma, eta=1.0 / max(abs(lam1), u_curv), lam1=lam1, r_conv=max(abs(g1), u),
        f_sigma1=max(abs(tau3) * sigma, u), gi=gi, kappa_sigma=abs(k4) * sigma * sigma / max(abs(lam1), u_curv),
        mantissa_bits=mantissa_bits,
    )
    sp = kibble_zurek_cardano_spawn(best_x, jet.v_unit, g1, lam1, tau3, k4, gi, rate)
    for cand in ((sp.branch_plus, sp.branch_minus) if sp.triggered else ()):
        if rem_fn() > 0 and (fc := metered_eval(cand)) < best_f:
            best_x, best_f = cand, fc
    return best_x, best_f
