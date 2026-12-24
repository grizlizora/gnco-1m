"""Gap 2: Anharmonic Citardauq barrier predictor, FD-HVP fallback, and C^d probe with CR gate."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, validate_vector


@dataclass(frozen=True)
class BarrierPrediction:
    """Predicted distance t_+ and barrier height Delta f_pred along direction v."""

    t_plus: float
    delta_f_pred: float
    is_convex_dead_end: bool


@dataclass(frozen=True)
class ComplexProbeResult:
    """Output of C^d complex-step probe with Cauchy-Riemann analyticity certificate."""

    funnel_direction: FloatArray
    cr_residual: float
    analytic_valid: bool


def make_fd_hvp(
    grad_fn: Callable[[FloatArray], FloatArray], mantissa_bits: int = 53
) -> Callable[[FloatArray, FloatArray], FloatArray]:
    """Central finite-difference HVP fallback (2 grad evals, optimal h = u^(1/3) * ||x||)."""
    u = native.u_mach_for_bits(mantissa_bits)
    c_h = u ** (1.0 / 3.0)

    def fd_hvp(x: FloatArray, v: FloatArray) -> FloatArray:
        vn = float(np.linalg.norm(v))
        if vn <= u:
            return np.zeros_like(x)
        h = c_h * max(1.0, float(np.linalg.norm(x))) / vn
        return np.ascontiguousarray((grad_fn(x + h * v) - grad_fn(x - h * v)) / (2.0 * h), dtype=np.float64)

    return fd_hvp


def citardauq_barrier_predictor(lam: float, tau3: float, kappa4: float) -> BarrierPrediction:
    """Exact cancellation-free Citardauq barrier root of q(t) = lam*t^2/2 + tau3*t^3/6 + k4*t^4/24."""
    if lam <= 0.0:
        return BarrierPrediction(t_plus=0.0, delta_f_pred=0.0, is_convex_dead_end=False)

    def eval_q(t: float) -> float:
        return 0.5 * lam * t * t + (tau3 / 6.0) * (t**3) + (kappa4 / 24.0) * (t**4)

    def eval_q2(t: float) -> float:
        return lam + tau3 * t + 0.5 * kappa4 * t * t

    a_coef, b_coef, c_coef = kappa4 / 6.0, 0.5 * tau3, lam
    roots: list[float] = []
    if abs(a_coef) <= 1e-15:
        if b_coef < 0.0:
            roots.append(-c_coef / b_coef)
    else:
        disc = b_coef * b_coef - 4.0 * a_coef * c_coef
        if disc >= 0.0:
            sqrt_d = math.sqrt(disc)
            for denom in (-b_coef + sqrt_d, -b_coef - sqrt_d):
                if abs(denom) > 1e-15:
                    roots.append(2.0 * c_coef / denom)

    barriers = [r for r in roots if r > 0.0 and eval_q2(r) <= 1e-12]
    if not barriers:
        return BarrierPrediction(t_plus=math.inf, delta_f_pred=math.inf, is_convex_dead_end=True)
    t_star = min(barriers)
    return BarrierPrediction(t_plus=t_star, delta_f_pred=max(0.0, eval_q(t_star)), is_convex_dead_end=False)


def estimate_anharmonic_scalars(
    hvp_fn: Callable[[FloatArray, FloatArray], FloatArray],
    x: FloatArray,
    v: FloatArray,
    step_eps: float | None = None,
) -> tuple[float, float, float]:
    """Estimates (lambda, tau3, kappa4) along unit direction v using HVPs around x."""
    xv = validate_vector(x, name="x")
    vv = validate_vector(v, expected_dim=xv.shape[0], name="v")
    v_unit = vv / max(float(np.linalg.norm(vv)), 1e-15)
    u = native.u_mach_for_bits(53)
    h = step_eps if step_eps is not None else (u ** (1.0 / 4.0)) * max(1.0, float(np.linalg.norm(xv)))
    lam = float(native.pairwise_dot(v_unit, hvp_fn(xv, v_unit)))
    lam_p = float(native.pairwise_dot(v_unit, hvp_fn(xv + h * v_unit, v_unit)))
    lam_m = float(native.pairwise_dot(v_unit, hvp_fn(xv - h * v_unit, v_unit)))
    return lam, (lam_p - lam_m) / (2.0 * h), (lam_p - 2.0 * lam + lam_m) / (h * h)


def complex_step_probe(
    grad_complex_fn: Callable[[np.ndarray], np.ndarray],
    x_star: FloatArray,
    v: FloatArray,
    hvp_v: FloatArray,
    radius: float | None = None,
    mantissa_bits: int = 53,
) -> ComplexProbeResult:
    """Evaluates g_C(x*, rv) = +Re(grad f(x* + i r v)) and Cauchy-Riemann analyticity gate."""
    xv = validate_vector(x_star, name="x_star")
    vv = validate_vector(v, expected_dim=xv.shape[0], name="v")
    hv = validate_vector(hvp_v, expected_dim=xv.shape[0], name="hvp_v")
    v_unit = vv / max(float(np.linalg.norm(vv)), 1e-15)
    u = native.u_mach_for_bits(mantissa_bits)
    r = radius if radius is not None else (u ** (1.0 / 4.0)) * max(1.0, float(np.linalg.norm(xv)))

    z_grad = np.asarray(grad_complex_fn(xv.astype(np.complex128) + 1j * r * v_unit))
    real_part = np.ascontiguousarray(np.real(z_grad), dtype=np.float64)
    imag_hvp = np.ascontiguousarray(np.imag(z_grad) / max(r, u), dtype=np.float64)
    if not (np.all(np.isfinite(real_part)) and np.all(np.isfinite(imag_hvp))):
        return ComplexProbeResult(np.zeros_like(xv), math.inf, False)
    cr_res = float(np.linalg.norm(imag_hvp - hv)) / (float(np.linalg.norm(hv)) + u)
    if cr_res >= 0.5:
        return ComplexProbeResult(np.zeros_like(xv), cr_res, False)
    funnel = real_part
    nrm = float(np.linalg.norm(funnel))
    if nrm > u:
        funnel = funnel / nrm
    return ComplexProbeResult(funnel_direction=funnel, cr_residual=cr_res, analytic_valid=True)
