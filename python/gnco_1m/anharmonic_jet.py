"""Upgrade 4: Single shared anharmonic jet J(x0, v*) across Gaps 2, 3 & 5 (Modes 1/2/3/3b)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray


@dataclass(frozen=True)
class AnharmonicJet:
    """Shared directional curvature & anharmonic jet (H0, lam1, tau3, kappa4) at (x0, v*)."""

    v_unit: FloatArray
    h0: FloatArray
    lam1: float
    tau3: float
    kappa4: float
    g_complex_dir: FloatArray | None
    cr_valid: bool
    evals_used: int
    mode: str
    t3_vec: FloatArray | None = None


def jet_min_cost(has_exact_hvp: bool, has_complex_grad: bool, avail_for_jet: int) -> int:
    """Minimum oracle evaluations required to construct the shared jet in the best fitting mode."""
    if has_exact_hvp and has_complex_grad:
        return 2
    if has_exact_hvp:
        return 3
    return 4 if avail_for_jet >= 4 else 2


def compute_shared_jet(
    x0: FloatArray,
    g0: FloatArray,
    v_dir: FloatArray,
    metered_hvp: Callable[[FloatArray, FloatArray], FloatArray],
    metered_grad: Callable[[FloatArray], FloatArray],
    metered_complex_grad: Callable[[np.ndarray], np.ndarray] | None,
    has_exact_hvp: bool,
    rem_fn: Callable[[], int],
    mantissa_bits: int = 53,
) -> AnharmonicJet | None:
    """Computes ONE shared jet J(x0, v*) reusing free g0: Modes 2 (2), 1 (3), 3 (4), 3b (2)."""
    u = native.u_mach_for_bits(mantissa_bits)
    v_nrm = float(np.linalg.norm(v_dir))
    if v_nrm <= u:
        return None
    v = np.ascontiguousarray(v_dir / v_nrm, dtype=np.float64)
    s_x = max(1.0, float(np.linalg.norm(x0)))

    # Mode 2: 1 exact HVP + 1 complex grad (2 evals total) with Cauchy-Riemann analyticity gate
    if has_exact_hvp and metered_complex_grad is not None and rem_fn() >= 2:
        h0 = metered_hvp(x0, v)
        if not bool(np.all(np.isfinite(h0))):
            return None
        lam1 = float(native.pairwise_dot(v, h0))
        r = (u**0.25) * s_x
        z_grad = np.asarray(metered_complex_grad(x0.astype(np.complex128) + 1j * r * v))
        re_g = np.ascontiguousarray(np.real(z_grad), dtype=np.float64)
        im_h = np.ascontiguousarray(np.imag(z_grad) / max(r, u), dtype=np.float64)
        if np.all(np.isfinite(re_g)) and np.all(np.isfinite(im_h)):
            cr_res = float(np.linalg.norm(im_h - h0)) / (float(np.linalg.norm(h0)) + u)
            if cr_res < 0.5:
                tau3 = -2.0 * float(native.pairwise_dot(v, re_g - g0)) / (r * r)
                kappa4 = -6.0 * float(native.pairwise_dot(v, im_h - h0)) / (r * r)
                re_nrm = float(np.linalg.norm(re_g))
                funnel = np.ascontiguousarray(re_g / re_nrm, dtype=np.float64) if re_nrm > u else None
                t3_vec = np.ascontiguousarray(-2.0 * (re_g - g0) / (r * r), dtype=np.float64)
                return AnharmonicJet(v, h0, lam1, tau3, kappa4, funnel, True, 2, "mode2_complex", t3_vec)
        if rem_fn() >= 2:
            h = (u**0.25) * s_x
            hp, hm = metered_hvp(x0 + h * v, v), metered_hvp(x0 - h * v, v)
            if not (bool(np.all(np.isfinite(hp))) and bool(np.all(np.isfinite(hm)))):
                return None
            lp, lm = float(native.pairwise_dot(v, hp)), float(native.pairwise_dot(v, hm))
            t3_fb = np.ascontiguousarray((hp - hm) / (2.0 * h), dtype=np.float64)
            t3_s, k4_s = (lp - lm) / (2.0 * h), (lp - 2.0 * lam1 + lm) / (h * h)
            return AnharmonicJet(v, h0, lam1, t3_s, k4_s, None, False, 4, "mode1_fallback", t3_fb)
        return AnharmonicJet(v, h0, lam1, 0.0, 0.0, None, False, 2, "mode2_cr_fail")

    # Mode 1: 3 exact HVPs at (0, +h, -h)
    if has_exact_hvp and rem_fn() >= 3:
        h = (u**0.25) * s_x
        h0 = metered_hvp(x0, v)
        if not bool(np.all(np.isfinite(h0))):
            return None
        lam1 = float(native.pairwise_dot(v, h0))
        hp, hm = metered_hvp(x0 + h * v, v), metered_hvp(x0 - h * v, v)
        if not (bool(np.all(np.isfinite(hp))) and bool(np.all(np.isfinite(hm)))):
            return None
        lp, lm = float(native.pairwise_dot(v, hp)), float(native.pairwise_dot(v, hm))
        t3_vec = np.ascontiguousarray((hp - hm) / (2.0 * h), dtype=np.float64)
        t3_s, k4_s = (lp - lm) / (2.0 * h), (lp - 2.0 * lam1 + lm) / (h * h)
        return AnharmonicJet(v, h0, lam1, t3_s, k4_s, None, False, 3, "mode1_hvp", t3_vec)

    # Mode 3: 4 symmetric Richardson grads at (+-h, +-2h), h = u^(1/5) * s_x, reusing free g0
    if not has_exact_hvp and rem_fn() >= 4:
        h = (u**0.2) * s_x
        gp1, gm1 = metered_grad(x0 + h * v), metered_grad(x0 - h * v)
        gp2, gm2 = metered_grad(x0 + 2.0 * h * v), metered_grad(x0 - 2.0 * h * v)
        if not all(bool(np.all(np.isfinite(a))) for a in (gp1, gm1, gp2, gm2)):
            return None
        h0 = np.ascontiguousarray((-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * h), dtype=np.float64)
        lam1, p0 = float(native.pairwise_dot(v, h0)), float(native.pairwise_dot(v, g0))
        pp1, pm1 = float(native.pairwise_dot(v, gp1)), float(native.pairwise_dot(v, gm1))
        pp2, pm2 = float(native.pairwise_dot(v, gp2)), float(native.pairwise_dot(v, gm2))
        tau3 = (-pp2 + 16.0 * pp1 - 30.0 * p0 + 16.0 * pm1 - pm2) / (12.0 * h * h)
        kappa4 = (pp2 - 2.0 * pp1 + 2.0 * pm1 - pm2) / (2.0 * (h**3))
        t3_raw = (-gp2 + 16.0 * gp1 - 30.0 * g0 + 16.0 * gm1 - gm2) / (12.0 * h * h)
        t3_vec = np.ascontiguousarray(t3_raw, dtype=np.float64)
        return AnharmonicJet(v, h0, lam1, tau3, kappa4, None, False, 4, "mode3_richardson", t3_vec)

    # Mode 3b: 2-grad cubic jet under tight budgets reusing free g0
    if not has_exact_hvp and rem_fn() >= 2:
        h = (u**0.25) * s_x
        gp1, gm1 = metered_grad(x0 + h * v), metered_grad(x0 - h * v)
        if not (bool(np.all(np.isfinite(gp1))) and bool(np.all(np.isfinite(gm1)))):
            return None
        h0 = np.ascontiguousarray((gp1 - gm1) / (2.0 * h), dtype=np.float64)
        lam1, p0 = float(native.pairwise_dot(v, h0)), float(native.pairwise_dot(v, g0))
        pp1, pm1 = float(native.pairwise_dot(v, gp1)), float(native.pairwise_dot(v, gm1))
        tau3 = (pp1 - 2.0 * p0 + pm1) / (h * h)
        t3_vec = np.ascontiguousarray((gp1 - 2.0 * g0 + gm1) / (h * h), dtype=np.float64)
        return AnharmonicJet(v, h0, lam1, tau3, 0.0, None, False, 2, "mode3b_cubic", t3_vec)

    return None
