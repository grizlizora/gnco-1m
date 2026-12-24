"""Gap 5: Bifurcation-safe adaptive sigma_dot(t), Kibble-Zurek jump, and exact Cardano spawn."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, validate_vector
from gnco_1m.tropical_ladder import moreau_tropical_branch, tropical_entropic_ladder

__all__ = [
    "CardanoSpawnResult",
    "adaptive_sigma_rate",
    "kibble_zurek_cardano_spawn",
    "moreau_tropical_branch",
    "solve_cubic_cardano_real",
    "tropical_entropic_ladder",
]


@dataclass(frozen=True)
class CardanoSpawnResult:
    """Fold-bifurcation branch pair spawned by exact Cardano cubic roots."""

    triggered: bool
    branch_plus: FloatArray
    branch_minus: FloatArray
    roots: tuple[float, ...]


def adaptive_sigma_rate(
    sigma: float,
    eta: float,
    lam1: float,
    r_conv: float,
    f_sigma1: float,
    gi: float,
    kappa_sigma: float,
    mantissa_bits: int = 53,
) -> float:
    """Dimensionless Gap 5 smoothing rate sigma_dot / sigma keeping kappa_sigma within FP range."""
    u = native.u_mach_for_bits(mantissa_bits)
    phi_fp = max(0.0, 1.0 - kappa_sigma * u)
    denom1 = max(sigma * max(f_sigma1, u), u)
    term1 = (eta * lam1 * lam1 * max(r_conv, u)) / denom1
    term2 = (eta * abs(lam1)) / (1.0 + max(gi, 0.0))
    return -phi_fp * min(term1, term2)


def solve_cubic_cardano_real(a3: float, a2: float, a1: float, a0: float) -> tuple[float, ...]:
    """Exact real roots of a3*s^3 + a2*s^2 + a1*s + a0 = 0 via depressed Cardano formula."""
    if not all(math.isfinite(v) for v in (a3, a2, a1, a0)):
        return ()
    if abs(a3) <= 1e-15:
        if abs(a2) <= 1e-15:
            r = (-a0 / a1) if abs(a1) > 1e-15 else float("nan")
            return (r,) if math.isfinite(r) else ()
        disc = a1 * a1 - 4.0 * a2 * a0
        if not math.isfinite(disc) or disc < 0.0:
            return ()
        sq = math.sqrt(disc)
        raw = ((-a1 - sq) / (2.0 * a2), (-a1 + sq) / (2.0 * a2))
        return tuple(r for r in raw if math.isfinite(r))
    b, c, d = a2 / a3, a1 / a3, a0 / a3
    if not all(math.isfinite(v) for v in (b, c, d)):
        return ()
    p = c - (b * b) / 3.0
    q = (2.0 * b * b * b) / 27.0 - (b * c) / 3.0 + d
    shift = -b / 3.0
    delta = 0.25 * q * q + (p * p * p) / 27.0
    if not all(math.isfinite(v) for v in (p, q, shift, delta)):
        return ()
    if delta > 0.0:
        sq = math.sqrt(delta)
        r = math.cbrt(-0.5 * q + sq) + math.cbrt(-0.5 * q - sq) + shift
        return (r,) if math.isfinite(r) else ()
    rho = math.sqrt(max(-(p * p * p) / 27.0, 0.0))
    if not math.isfinite(rho) or rho <= 1e-15:
        return (shift,) if math.isfinite(shift) else ()
    theta = math.acos(max(-1.0, min(1.0, -0.5 * q / rho))) / 3.0
    mag = 2.0 * math.cbrt(rho)
    roots = [mag * math.cos(theta + k * (2.0 * math.pi / 3.0)) + shift for k in range(3)]
    return tuple(sorted(r for r in roots if math.isfinite(r)))


def kibble_zurek_cardano_spawn(
    x_t: FloatArray,
    v1: FloatArray,
    g1: float,
    lam1: float,
    c3: float,
    c4: float,
    gi: float,
    dlam_dlnsigma: float,
) -> CardanoSpawnResult:
    """When Gi >= 1 and d(lam1)/d(ln(1/sigma)) < 0, jumps fold via exact Cardano roots."""
    xv = validate_vector(x_t, name="x_t")
    vv = validate_vector(v1, expected_dim=xv.shape[0], name="v1")
    v_unit = vv / max(float(np.linalg.norm(vv)), 1e-15)
    if not all(math.isfinite(v) for v in (g1, lam1, c3, c4, gi, dlam_dlnsigma)):
        return CardanoSpawnResult(False, xv.copy(), xv.copy(), ())
    if gi < 1.0 or dlam_dlnsigma >= 0.0:
        return CardanoSpawnResult(False, xv.copy(), xv.copy(), ())
    roots = tuple(r for r in solve_cubic_cardano_real(c4 / 6.0, 0.5 * c3, lam1, g1) if math.isfinite(r))
    if not roots:
        return CardanoSpawnResult(False, xv.copy(), xv.copy(), ())
    bp, bm = xv + roots[-1] * v_unit, xv + roots[0] * v_unit
    if not (bool(np.all(np.isfinite(bp))) and bool(np.all(np.isfinite(bm)))):
        return CardanoSpawnResult(False, xv.copy(), xv.copy(), ())
    return CardanoSpawnResult(True, bp, bm, roots)
