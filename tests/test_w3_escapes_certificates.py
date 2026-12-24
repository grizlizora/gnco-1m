"""Wave 3 falsifiable oracles (U4): Gaps 1, 2, 3, 4, and 5 Cardano fold spawn."""

from __future__ import annotations

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.homotopy_anneal import kibble_zurek_cardano_spawn, moreau_tropical_branch, tropical_entropic_ladder
from gnco_1m.mountain_pass import citardauq_barrier_predictor, complex_step_probe
from gnco_1m.mountain_pass_gad import shrinking_dimer_gad_ep2
from gnco_1m.structured_lift import sobol_wkb_hjb_step, tropical_gsod_escape


def test_gap1_gauge_coupled_lower_bound_turns_neg_inf_into_finite_cert() -> None:
    """Gap 1: Indefinite quadratic (inf=-inf) + quartic -> certified finite L_gauge <= f*."""
    a = np.array([-2.0, -4.0, -1.0, 3.0], dtype=np.float64)
    b = np.array([0.0, 0.5, -0.25, 1.0], dtype=np.float64)
    c = np.array([1.0, 2.0, 0.5, 1.0], dtype=np.float64)

    def f_exact(x: np.ndarray) -> float:
        return float(np.sum(0.5 * a * x**2 + b * x + 0.25 * c * x**4))

    # Find exact coordinatewise global min by dense grid per coordinate
    f_star = 0.0
    xs_grid = np.linspace(-5.0, 5.0, 20001)
    for ai, bi, ci in zip(a, b, c, strict=True):
        f_star += float(np.min(0.5 * ai * xs_grid**2 + bi * xs_grid + 0.25 * ci * xs_grid**4))

    primal = f_exact(np.array([1.414, 1.4, 1.4, -0.3]))
    lower, gap, fp_margin, certified = native.gauge_dual_certificate(a, b, c, primal, 53)
    assert certified and np.isfinite(lower)
    assert lower <= f_star + 1e-6
    assert lower <= primal + fp_margin and gap >= 0.0
    assert native.tropical_charts_bound([lower, lower + 1.5, lower - 0.25]) == lower - 0.25


def test_gap2_gad_ep2_and_complex_probe_escape_strict_local_minimum() -> None:
    """Gap 2: Escapes strict local min (grad=0, H>0) to index-1 saddle without cycling."""
    # Double-well + orthogonal quadratic: f(x0, x1) = (x0^2 - 1)^2/4 + 2*x1^2
    # Strict local minima at (+/-1, 0), index-1 saddle at (0, 0).
    def grad_fn(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] * (x[0] ** 2 - 1.0), 4.0 * x[1]], dtype=np.float64)

    def grad_complex(z: np.ndarray) -> np.ndarray:
        return np.array([z[0] * (z[0] ** 2 - 1.0), 4.0 * z[1]], dtype=np.complex128)

    def hvp_fn(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.array([(3.0 * x[0] ** 2 - 1.0) * v[0], 4.0 * v[1]], dtype=np.float64)

    x_min = np.array([1.0, 0.0], dtype=np.float64)
    v_dir = np.array([1.0, 0.0], dtype=np.float64)
    # 1) Complex-step probe points strictly toward the saddle (-1, 0) via 3rd derivative +6
    probe = complex_step_probe(grad_complex, x_min, v_dir, hvp_fn(x_min, v_dir))
    assert probe.analytic_valid and probe.cr_residual < 1e-4
    assert probe.funnel_direction[0] < -0.99

    # 2) Citardauq predicts exact barrier at t=1.0, delta_f = 0.25 along (-1, 0)
    pred = citardauq_barrier_predictor(lam=2.0, tau3=-6.0, kappa4=6.0)
    assert not pred.is_convex_dead_end and abs(pred.t_plus - 1.0) < 1e-6
    assert citardauq_barrier_predictor(lam=2.0, tau3=0.0, kappa4=6.0).is_convex_dead_end

    # 3) GAD-EP2 climbs from strict local minimum x=(1,0) to index-1 saddle (0,0)
    res = shrinking_dimer_gad_ep2(grad_fn, hvp_fn, x_min, probe.funnel_direction, max_steps=160)
    assert res.reached_saddle and res.lambda1 < -0.5
    assert float(np.linalg.norm(res.x_saddle)) < 1e-3


def test_gap3_gsod_tropical_escape_and_sobol_wkb_hjb() -> None:
    """Gap 3: G-SOD escapes spurious matrix-sensing min with EFS_gen > 1 and zero NaN."""
    # Symmetric rank-1 matrix sensing: h(x) = 0.25 * ||x x^T - u* u*^T||_F^2, u* = (2, 0, 0, 0)
    # Spurious stationary point x_hat = (0, 0.01, 0, 0) has outer curvature G = -(u* u*^T) -> neg eig!
    u_star = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x_hat = np.array([0.0, 0.1, 0.0, 0.0], dtype=np.float64)
    v_hat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def ms_eval(x: np.ndarray) -> float:
        diff = np.outer(x, x) - np.outer(u_star, u_star)
        return 0.25 * float(np.sum(diff * diff))

    # At x_hat, Phi(x)=x x^T: H_GN[v] = (x^T x) v + (x^T v) x, G_outer[v] = (x x^T - u* u*^T) v
    h_gn_v = float(np.dot(x_hat, x_hat)) * v_hat + float(np.dot(x_hat, v_hat)) * x_hat
    g_out_v = (np.outer(x_hat, x_hat) - np.outer(u_star, u_star)) @ v_hat
    res = tropical_gsod_escape(ms_eval, x_hat, v_hat, h_gn_v, g_out_v)
    assert res.efs_gen > 1.0 and res.escaped
    assert np.all(np.isfinite(res.x_escaped)) and res.fun_escaped < ms_eval(x_hat)

    # k-D Sobol WKB HJB moves toward global basin without NN training
    basis = [np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])]
    hjb = sobol_wkb_hjb_step(ms_eval, x_hat, basis, lam_disc=0.5, radius=2.5, n_quad_pow2=4)
    assert hjb.improved and hjb.fun_next < ms_eval(x_hat)


def test_gap4_tropical_preserves_narrow_deep_min_and_dpp_invariance() -> None:
    """Gap 4: T_1=0 Moreau preserves narrow deep min; DPP is scale-invariant; ESS >= sqrt(M)."""
    # Wide shallow basin at x = -2 (depth -1, width 1.5) vs narrow deep spike at x = +2 (depth -5, width 0.08)
    def wide_vs_deep(x: np.ndarray) -> float:
        x0 = float(x[0])
        return -1.0 * np.exp(-((x0 + 2.0) ** 2) / 2.25) - 5.0 * np.exp(-((x0 - 2.0) ** 2) / 0.0064)

    probes = [np.array([dx], dtype=np.float64) for dx in np.linspace(-3.0, 3.0, 61)]
    # Gaussian smoothing at sigma=1.0 prefers wide shallow (-2); T_1=0 Moreau preserves narrow deep (+2)!
    rng = np.random.default_rng(1)
    z = rng.standard_normal(4000)
    gauss_wide = float(np.mean([wide_vs_deep(np.array([-2.0 + zi])) for zi in z]))
    gauss_deep = float(np.mean([wide_vs_deep(np.array([2.0 + zi])) for zi in z]))
    assert gauss_wide < gauss_deep  # Proves Gaussian smoothing suffers basin inversion!

    env_val, y_moreau = moreau_tropical_branch(wide_vs_deep, np.array([0.0]), tau=20.0, probe_offsets=probes)
    assert env_val < -4.0 and abs(float(y_moreau[0]) - 2.0) < 0.15

    # Multi-branch tropical_entropic_ladder: T_0 == 0, T_1 > 0, replica exchange preserves deep min
    bx, bvals, temps = tropical_entropic_ladder(
        wide_vs_deep, [np.array([0.0]), np.array([-2.0])], [20.0, 2.0], np.array([1.0]), probes[::5], seed=42
    )
    assert temps[0] == 0.0 and temps[1] > 0.0 and len(bx) == 2 and bvals[0] <= bvals[1]

    # ESS >= sqrt(M) and tangential scale-invariant DPP forces (zero-copy PyArray1 / PyArray2)
    energies = [0.0, 1.0, 5.0, 20.0, 100.0, 2.0, 3.0, 8.0, 9.0]
    beta, weights, ess = native.wfr_solve_ess_beta(energies, 0.8)
    assert isinstance(weights, np.ndarray) and beta >= 0.0 and ess >= np.sqrt(len(energies)) - 1e-6

    pts = [[1.0, 0.2, -0.5], [-0.4, 1.1, 0.3], [0.2, -0.9, 0.8], [-0.8, -0.3, -0.6]]
    w4 = [0.25, 0.25, 0.25, 0.25]
    f1 = native.dpp_tangential_forces(pts, w4)
    f2 = native.dpp_tangential_forces([[17.5 * v for v in p] for p in pts], w4)
    assert isinstance(f1, np.ndarray) and f1.shape == (4, 3) and np.allclose(f1, f2, atol=1e-12)
    mean_p = np.mean(pts, axis=0)
    for p_i, fi in zip(pts, f1, strict=True):
        u_i = (np.asarray(p_i) - mean_p) / np.linalg.norm(np.asarray(p_i) - mean_p)
        assert abs(float(np.dot(fi, u_i))) < 1e-12

    # Gap 5 Cardano fold spawn
    spawn = kibble_zurek_cardano_spawn(
        np.zeros(2), np.array([1.0, 0.0]), g1=0.0, lam1=-1.0, c3=0.0, c4=6.0, gi=1.5, dlam_dlnsigma=-0.5
    )
    assert spawn.triggered and abs(spawn.branch_plus[0] - 1.0) < 1e-12 and abs(spawn.branch_minus[0] + 1.0) < 1e-12
