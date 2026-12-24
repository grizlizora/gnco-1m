"""Unit tests for stack-only Rust exact Gram eigensolver, EP3 guard, Clifford rotor & MAD-ACI."""

from __future__ import annotations

import math

import numpy as np

from gnco_1m import _gnco_native as nat


def test_pow2_exp_scale_and_gram_preconditioning() -> None:
    """power_of_two_exp & scale_pow2 handle normal, subnormal & 1e+-200 with zero mantissa loss."""
    assert nat.py_power_of_two_exp(1.0) == 0 and nat.py_power_of_two_exp(8.0) == 3
    assert nat.py_power_of_two_exp(0.25) == -2 and nat.py_power_of_two_exp(0.0) == 0
    sub_exp = nat.py_power_of_two_exp(1e-315)
    assert -1060 <= sub_exp <= -1030
    for val, shift in ((1.375, 650), (3.141592653589793, -650), (1e200, -1100), (1e-200, 1100)):
        scaled = nat.py_scale_pow2(val, shift)
        assert math.isfinite(scaled) and nat.py_scale_pow2(scaled, -shift) == val
    assert nat.py_scale_pow2(1.0, -2_000_000_000) == 0.0 and math.isinf(nat.py_scale_pow2(1.0, 2_000_000_000))

    g = np.array([[1e12, 2e5, 3e-1], [2e5, 4e0, 5e-6], [3e-1, 5e-6, 1e-12]], dtype=np.float64)
    g_pre_flat, exps = nat.py_precondition_gram_pow2(np.ascontiguousarray(g.ravel()), 3)
    g_pre = g_pre_flat.reshape(3, 3)
    assert len(exps) == 3 and all(1.0 <= g_pre[i, i] < 4.0 for i in range(3))


def test_jacobi_eigh_full_rank_and_mp_knee() -> None:
    """jacobi_eigh_sym matches np.linalg.eigh <1e-12; Cholesky detects 3-vector dependence."""
    rng = np.random.default_rng(401)
    b = rng.normal(size=(6, 6))
    a = np.ascontiguousarray(0.5 * (b + b.T) + 4.0 * np.eye(6), dtype=np.float64)
    evals, evecs_flat, full_rank = nat.gram_exact_eigh(np.ascontiguousarray(a.ravel()), 6)
    evecs = evecs_flat.reshape(6, 6)
    ref_w, _ = np.linalg.eigh(a)
    assert full_rank is True
    assert float(np.max(np.abs(evals - ref_w))) < 1e-12
    assert float(np.max(np.abs(evecs.T @ evecs - np.eye(6)))) < 1e-12
    assert float(np.max(np.abs(evecs @ np.diag(evals) @ evecs.T - a))) < 1e-12

    # 3-vector collinearity: v3 = v1 + v2 with v1 _|_ v2 (pairwise cosines 0 and 1/sqrt(2), not 1!)
    v1 = np.array([1.0, 0.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0, 0.0])
    v3 = v1 + v2
    vecs_dep = np.stack([v1, v2, v3], axis=0)
    g_dep = np.ascontiguousarray((vecs_dep @ vecs_dep.T).ravel(), dtype=np.float64)
    _, _, is_full_dep = nat.gram_exact_eigh(g_dep, 3)
    assert is_full_dep is False

    # Spiked spectrum vs flat bulk
    assert nat.py_marchenko_pastur_knee_rank([100.0, 45.0, 1.1, 1.0, 0.9, 0.8], 10, 200) == 2
    assert nat.py_marchenko_pastur_knee_rank([1.05, 1.02, 1.0, 0.99, 0.97, 0.95], 50, 50) == 1
    # SignedSecantMetric collinear eviction against newest stored vector [e1, e2] + e2 preserves full rank!
    e1, e2 = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    buf_len, is_full = nat.py_secant_push_and_rank([(e1, e1), (e2, e2), (e2, e2)], 6)
    assert buf_len == 2 and is_full is True


def test_ep3_guard_and_eberlein_non_normality() -> None:
    """Ep3Guard separates 2/3-cycles from 3D; Eberlein is 0 on normal & safe to 1e+-200."""
    # 3D orthonormal frame -> volume = 1.0
    vol_3d = nat.ep3_guard_step([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert abs(vol_3d - 1.0) < 1e-5
    # 2-cycle -> volume = 0.0
    vol_2c = nat.ep3_guard_step([[1.0, 0.5, 0.0], [-1.0, 0.5, 0.0], [1.0, 0.5, 0.0]])
    assert vol_2c < 1e-6
    # Planar 3-cycle -> volume = 0.0
    vol_3c = nat.ep3_guard_step([[1.0, 0.0, 0.0], [-0.5, 0.8660254, 0.0], [-0.5, -0.8660254, 0.0]])
    assert vol_3c < 1e-6

    sym = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, -1.0, 4.0]], dtype=np.float64)
    assert nat.py_eberlein_non_normality_3x3(np.ascontiguousarray(sym.ravel())) < 1e-14
    jordan = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    eta_base = nat.py_eberlein_non_normality_3x3(np.ascontiguousarray(jordan.ravel()))
    eta_hi = nat.py_eberlein_non_normality_3x3(np.ascontiguousarray((jordan * 1e200).ravel()))
    eta_lo = nat.py_eberlein_non_normality_3x3(np.ascontiguousarray((jordan * 1e-200).ravel()))
    assert eta_base > 0.2 and abs(eta_hi - eta_base) < 1e-12 and abs(eta_lo - eta_base) < 1e-12


def test_clifford_rotor_quintic_c2_and_robust_mad_aci() -> None:
    """Clifford rotor preserves ||p|| <1e-12 & (d-2) perp; quintic is C^2; MAD-ACI survives 1e12."""
    rng = np.random.default_rng(402)
    p = np.ascontiguousarray(rng.normal(size=32), dtype=np.float64)
    neg_g = np.ascontiguousarray(rng.normal(size=32), dtype=np.float64)
    # Build vector w strictly orthogonal to both p and neg_g
    w = rng.normal(size=32)
    e1 = p / np.linalg.norm(p)
    u2 = neg_g - float(np.dot(neg_g, e1)) * e1
    e2 = u2 / np.linalg.norm(u2)
    w = w - float(np.dot(w, e1)) * e1 - float(np.dot(w, e2)) * e2

    p_rot, theta = nat.clifford_rotate_momentum(p, neg_g, 0.25)
    assert 0.0 < theta <= 0.25 + 1e-15
    rel_norm_err = abs(float(np.linalg.norm(p_rot)) - float(np.linalg.norm(p))) / float(np.linalg.norm(p))
    assert rel_norm_err < 1e-12
    assert abs(float(np.dot(p_rot, w))) < 1e-12
    assert float(np.dot(p_rot, neg_g)) > float(np.dot(p, neg_g))
    # NaN max_angle returns 0 without mutating; 1e160 scale never overflows!
    p_nan, th_nan = nat.clifford_rotate_momentum(p, neg_g, float("nan"))
    assert th_nan == 0.0 and bool(np.array_equal(p_nan, p))
    p_hi, th_hi = nat.clifford_rotate_momentum(p * 1e160, neg_g * 1e160, 0.25)
    assert th_hi > 0.0 and bool(np.all(np.isfinite(p_hi)))
    assert abs(float(np.linalg.norm(p_hi * 1e-160)) - float(np.linalg.norm(p))) / float(np.linalg.norm(p)) < 1e-12

    assert nat.quintic_c2_switch(0.0) == 1.0 and nat.quintic_c2_switch(1.0) == 0.0
    assert abs(nat.quintic_c2_switch(0.5) - 0.5) < 1e-15
    h = 1e-4
    # s'(0)=s''(0)=0 and s'(1)=s''(1)=0
    assert abs((nat.quintic_c2_switch(h) - nat.quintic_c2_switch(0.0)) / h) < 1e-7
    assert abs((nat.quintic_c2_switch(1.0) - nat.quintic_c2_switch(1.0 - h)) / h) < 1e-7
    vals = [nat.quintic_c2_switch(k / 20.0) for k in range(21)]
    assert all(vals[i] >= vals[i + 1] for i in range(20))

    nominal = [1.0 + 0.1 * ((k % 5) - 2) for k in range(20)]
    alpha_clean, _, med_c, mad_c = nat.robust_mad_aci_step(nominal, 0.1, 0.05)
    spiked = nominal[:10] + [1e12] + nominal[10:]
    alpha_spiked, _, med_s, mad_s = nat.robust_mad_aci_step(spiked, 0.1, 0.05)
    assert 0.005 <= alpha_clean <= 0.5 and 0.005 <= alpha_spiked <= 0.5
    assert abs(med_s - med_c) < 0.15 and abs(mad_s - mad_c) < 0.15
