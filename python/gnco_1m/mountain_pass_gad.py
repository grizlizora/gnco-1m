"""Gap 2: Shrinking-Dimer GAD + PT-symmetric EP2 pusher + deflation + St(2,d) ridge deflector."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, validate_vector


@dataclass(frozen=True)
class SaddleEscapeResult:
    """Result of climbing from a strict local minimum to an index-1 mountain pass."""

    x_saddle: FloatArray
    escape_direction: FloatArray
    lambda1: float
    grad_norm: float
    steps_used: int
    reached_saddle: bool


def _deflate_orthogonal(vec: FloatArray, basis: list[FloatArray]) -> FloatArray:
    out = vec.copy()
    for q in basis:
        out = out - float(native.pairwise_dot(q, out)) * q
    nrm = float(np.linalg.norm(out))
    return out / nrm if nrm > 1e-15 else out


def _repulsive_memory_grad(x: FloatArray, visited: list[FloatArray], width: float) -> FloatArray:
    if not visited:
        return np.zeros_like(x)
    g_mem = np.zeros_like(x)
    inv_w2 = 1.0 / max(width * width, 1e-12)
    for xs in visited:
        diff = x - xs
        dist_sq = float(native.pairwise_dot(diff, diff))
        weight = math.exp(-0.5 * dist_sq * inv_w2)
        g_mem = g_mem - weight * inv_w2 * diff
    return g_mem


def shrinking_dimer_gad_ep2(
    grad_fn: Callable[[FloatArray], FloatArray],
    hvp_fn: Callable[[FloatArray, FloatArray], FloatArray],
    x_start: FloatArray,
    v_init: FloatArray,
    max_steps: int = 120,
    visited_saddles: list[FloatArray] | None = None,
    deflation_dirs: list[FloatArray] | None = None,
    step_scale: float = 0.25,
) -> SaddleEscapeResult:
    """Climbs from strict local minimum via PT-EP2 pusher into Lyapunov-stable GAD index-1 saddle."""
    x = validate_vector(x_start, name="x_start").copy()
    v = validate_vector(v_init, expected_dim=x.shape[0], name="v_init").copy()
    v = v / max(float(np.linalg.norm(v)), 1e-15)
    visited, defl = visited_saddles or [], deflation_dirs or []
    if defl:
        v = _deflate_orthogonal(v, defl)
    v2 = np.roll(v, 1)
    v2 = v2 - float(native.pairwise_dot(v, v2)) * v
    v2_nrm = float(np.linalg.norm(v2))
    v2 = v2 / v2_nrm if v2_nrm > 1e-15 else np.zeros_like(v)

    u_ep = np.zeros_like(x)
    l_hat, lam1, grad_norm, reached = 1.0, 1.0, float("inf"), False
    u_mach, mem_width = native.u_mach_for_bits(53), max(1.0, float(np.linalg.norm(x)))

    for step in range(1, max_steps + 1):
        try:
            g = validate_vector(grad_fn(x), expected_dim=x.shape[0], name="grad")
            if visited:
                g = g + _repulsive_memory_grad(x, visited, mem_width)
            hv = validate_vector(hvp_fn(x, v), expected_dim=x.shape[0], name="hvp")
        except ValueError:
            return SaddleEscapeResult(x, v, lam1, grad_norm, step, False)
        lam1, hv_norm = float(native.pairwise_dot(v, hv)), float(np.linalg.norm(hv))
        grad_norm = float(np.linalg.norm(g))
        if not (math.isfinite(lam1) and math.isfinite(hv_norm) and math.isfinite(grad_norm)):
            return SaddleEscapeResult(x, v, lam1, grad_norm, step, False)
        l_hat = max(l_hat, hv_norm)

        # Check convergence to an index-1 saddle (negative curvature + vanishing gradient).
        if lam1 < 0.0 and grad_norm <= 1e-4 * max(1.0, l_hat):
            reached = True
            return SaddleEscapeResult(x, v, lam1, grad_norm, step, True)

        # Adaptive scale-free time step (K7).
        dt = step_scale / max(l_hat, grad_norm, 1.0)
        if lam1 > 0.0:
            # Inside strict local minimum: PT-symmetric EP2 pusher (Delta_EP = 0 => Theta(sqrt(lam1*L))).
            gamma_ep = math.sqrt(lam1 * l_hat)
            u_ep = u_ep + dt * (gamma_ep * v - 0.5 * g)
            u_nrm = float(np.linalg.norm(u_ep))
            if u_nrm > 1.0:
                u_ep = u_ep / u_nrm
            x = x + dt * (gamma_ep * v + u_ep)
        else:
            # Past inflection (lam1 <= 0): kappa == 0, pure Lyapunov-stable GAD!
            u_ep.fill(0.0)
            gv = float(native.pairwise_dot(g, v))
            gad_vel = -g + 2.0 * gv * v
            x = x + dt * gad_vel
            # Check St(2, d) second mode: if lam2 < 0 (index-2 ridge), deflect onto index-1 pass.
            if v2_nrm > 1e-15:
                try:
                    hv2: FloatArray | None = validate_vector(hvp_fn(x, v2), expected_dim=x.shape[0], name="hvp2")
                except ValueError:
                    hv2 = None
                if hv2 is not None and bool(np.all(np.isfinite(hv2))):
                    lam2 = float(native.pairwise_dot(v2, hv2))
                    if lam2 < 0.5 * lam1:
                        x = x - dt * float(native.pairwise_dot(g, v2)) * v2
                        v2 = v2 - dt * (hv2 - lam2 * v2 - float(native.pairwise_dot(v, hv2)) * v)
                        v2 = v2 - float(native.pairwise_dot(v, v2)) * v
                        v2_nrm = float(np.linalg.norm(v2))
                        if v2_nrm > u_mach:
                            v2 = v2 / v2_nrm

        # Dimer rotation toward softest eigenvector of Hessian.
        v_rot = hv - lam1 * v
        v = v - dt * v_rot
        if defl:
            v = _deflate_orthogonal(v, defl)
        vn = float(np.linalg.norm(v))
        if vn > u_mach:
            v = v / vn

    return SaddleEscapeResult(x, v, lam1, grad_norm, max_steps, reached)
