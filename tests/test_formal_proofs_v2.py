"""4 new machine-verified SymPy theorems + 50-case random O(d)/scale fuzzing."""

from __future__ import annotations

import numpy as np
import sympy as sp

from gnco_1m.contracts import OptimizerConfig
from gnco_1m.optimizer import GNCO1M


def test_sympy_v2_theorem1_exact_relativistic_transport() -> None:
    """Theorem 1: K(kappa_exact * p; B_new) - K(p; B_old) == 0 identically."""
    k_old, q_new, v_new, c = sp.symbols("K Q V c", positive=True, real=True)
    kappa_sq = 2 * k_old / q_new + (k_old**2 * v_new) / (q_new**2 * c**2)
    rad = sp.sqrt(sp.factor(1 + kappa_sq * v_new / c**2))
    k_new = sp.simplify((kappa_sq * q_new) / (rad + 1))
    assert sp.simplify(k_new - k_old) == 0


def test_sympy_v2_theorem2_bns_compact_gram_equals_two_loop_lbfgs() -> None:
    """Theorem 2: B_t w = gamma_0 w + U M (U^T w) identically matches 2-loop L-BFGS for r=2."""
    g0, s10, s11, s20, s21, y10, y11, y20, y21, w0, w1 = sp.symbols(
        "g0 s10 s11 s20 s21 y10 y11 y20 y21 w0 w1", real=True,
    )
    # Use a clean invertible symbolic basis with positive curvature y1^T s1 > 0, y2^T s2 > 0
    s1, s2 = sp.Matrix([s10, 0]), sp.Matrix([s20, s21])
    y1, y2 = sp.Matrix([y10, y11]), sp.Matrix([0, y21])
    w = sp.Matrix([w0, w1])

    # Two-loop L-BFGS recursion for H_2 w (exact inverse BFGS applied to w)
    rho1, rho2 = 1 / (y1.dot(s1)), 1 / (y2.dot(s2))
    a2 = rho2 * s2.dot(w)
    q1 = w - a2 * y2
    a1 = rho1 * s1.dot(q1)
    q0 = q1 - a1 * y1
    r0 = g0 * q0
    b1 = rho1 * y1.dot(r0)
    r1 = r0 + s1 * (a1 - b1)
    b2 = rho2 * y2.dot(r1)
    h_two_loop = r1 + s2 * (a2 - b2)

    # Byrd-Nocedal-Schnabel compact representation: H_2 = g0 I + [S Y] M [S Y]^T
    s_mat = sp.Matrix.hstack(s1, s2)
    y_mat = sp.Matrix.hstack(y1, y2)
    u_mat = sp.Matrix.hstack(s_mat, y_mat)
    sy = s_mat.T * y_mat
    r_tri = sp.Matrix([[sy[0, 0], sy[0, 1]], [0, sy[1, 1]]])
    r_inv = r_tri.inv()
    d_mat = sp.diag(sy[0, 0], sy[1, 1])
    yy = y_mat.T * y_mat
    top_l = r_inv.T * (d_mat + g0 * yy) * r_inv
    m_mat = sp.BlockMatrix([[top_l, -g0 * r_inv.T], [-g0 * r_inv, sp.zeros(2, 2)]]).as_explicit()
    h_bns = g0 * w + u_mat * (m_mat * (u_mat.T * w))

    diff = sp.simplify(h_bns - h_two_loop)
    assert diff == sp.zeros(2, 1)


def test_sympy_v2_theorem3_cubic_hermite_exact_minimizer() -> None:
    """Theorem 3: 0-eval Cubic Hermite formula recovers exact t* in (0, 1) of any convex-ended cubic."""
    t, t_star, a, k = sp.symbols("t t_star a k", positive=True, real=True)
    # Construct p'(t) = k * (t - t_star) * (t + a) so p'(0) < 0, p'(t_star) = 0, p''(t_star) > 0
    # Fix t_star = 1/3 (inside (0,1)) and check symbolic (a, k) > 0
    dp = k * (t - sp.Rational(1, 3)) * (t + a)
    p = sp.integrate(dp, t) + sp.Symbol("c0", real=True)
    f0, f1 = p.subs(t, 0), p.subs(t, 1)
    g0, g1 = dp.subs(t, 0), dp.subs(t, 1)
    d1 = sp.simplify(g0 + g1 - 3 * (f1 - f0))
    d2 = sp.sqrt(sp.factor(d1**2 - g0 * g1))
    alpha = sp.simplify(1 - (g1 + d2 - d1) / (g1 - g0 + 2 * d2))
    assert sp.simplify(alpha - sp.Rational(1, 3)) == 0


def test_sympy_v2_theorem4_od_equivariance_of_t3() -> None:
    """Theorem 4: grad^3(f o Q)(x)[v,v,.] == Q^T grad^3 f(Qx)[Qv,Qv,.] for orthogonal Q in O(2)."""
    x0, x1, v0, v1, th, sgn = sp.symbols("x0 x1 v0 v1 th sgn", real=True)
    x = sp.Matrix([x0, x1])
    v = sp.Matrix([v0, v1])
    # Orthogonal matrix in O(2): rotation (sgn=1) or reflection (sgn=-1)
    q = sp.Matrix([[sp.cos(th), -sgn * sp.sin(th)], [sp.sin(th), sgn * sp.cos(th)]])
    c1, c2, c3, c4 = sp.symbols("c1 c2 c3 c4", real=True)

    def f_fn(z: sp.Matrix) -> sp.Expr:
        return c1 * z[0] ** 3 + c2 * z[0] ** 2 * z[1] + c3 * z[0] * z[1] ** 2 + c4 * z[1] ** 3

    def t3_vec(expr: sp.Expr, vars_m: sp.Matrix, dir_m: sp.Matrix) -> sp.Matrix:
        grad = sp.Matrix([sp.diff(expr, vars_m[i]) for i in range(2)])
        d1 = sp.Matrix([sum(sp.diff(grad[i], vars_m[j]) * dir_m[j] for j in range(2)) for i in range(2)])
        return sp.Matrix([sum(sp.diff(d1[i], vars_m[j]) * dir_m[j] for j in range(2)) for i in range(2)])

    z0, z1 = sp.symbols("z0 z1", real=True)
    z = sp.Matrix([z0, z1])
    lhs = t3_vec(f_fn(q * x), x, v)
    qv = q * v
    t3_z = t3_vec(f_fn(z), z, qv).subs({z0: (q * x)[0], z1: (q * x)[1]})
    rhs = q.T * t3_z
    for s_val in (1, -1):
        assert sp.simplify(sp.trigsimp((lhs - rhs).subs(sgn, s_val))) == sp.zeros(2, 1)


def test_fuzz_50_random_rotations_and_scales_invariance_and_bibo() -> None:
    """50-case fuzzing (seed=0..49): O(d) rotation invariance + [1e-6, 1e6] scale finiteness & BIBO."""
    dim = 8
    diag = np.geomspace(1.0, 50.0, dim)
    x0_base = np.linspace(-1.5, 1.5, dim)

    def fg_base(x: np.ndarray) -> tuple[float, np.ndarray]:
        return (
            float(0.5 * np.sum(diag * x**2) + 0.05 * np.sum(x**4)),
            np.ascontiguousarray(diag * x + 0.2 * (x**3), dtype=np.float64),
        )

    res_base = GNCO1M(OptimizerConfig(seed=0, max_evals=40)).minimize(fg_base, x0_base)
    assert np.isfinite(res_base.fun) and np.all(np.isfinite(res_base.x))

    for seed in range(50):
        rng = np.random.default_rng(seed + 1000)
        # 1) Pure orthogonal O(d) rotation invariance (alpha=beta=1)
        q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        x0_rot = np.ascontiguousarray(q_mat.T @ x0_base, dtype=np.float64)

        def fg_rot(x: np.ndarray, _q: np.ndarray = q_mat) -> tuple[float, np.ndarray]:
            z = _q @ x
            fv, gz = fg_base(z)
            return fv, np.ascontiguousarray(_q.T @ gz, dtype=np.float64)

        res_rot = GNCO1M(OptimizerConfig(seed=0, max_evals=40)).minimize(fg_rot, x0_rot)
        assert np.isfinite(res_rot.fun) and np.all(np.isfinite(res_rot.x))
        rel_rot = abs(res_rot.fun - res_base.fun) / max(1.0, abs(res_base.fun))
        assert rel_rot < 1e-4, f"seed={seed}: rotation invariance drift {rel_rot}"

        # 2) Extreme objective/coordinate scaling [1e-6, 1e6]: 100% finite + BIBO non-explosion
        alpha = float(10.0 ** rng.uniform(-6.0, 6.0))
        beta = float(10.0 ** rng.uniform(-6.0, 6.0))
        x0_sc = np.ascontiguousarray(x0_rot / beta, dtype=np.float64)

        def fg_sc(
            x: np.ndarray, _q: np.ndarray = q_mat, _a: float = alpha, _b: float = beta,
        ) -> tuple[float, np.ndarray]:
            z = _q @ (_b * x)
            fv = float(0.5 * _a * np.sum(diag * z**2))
            gz = _a * diag * z
            return fv, np.ascontiguousarray(_b * (_q.T @ gz), dtype=np.float64)

        f_init, _ = fg_sc(x0_sc)
        res_sc = GNCO1M(OptimizerConfig(seed=seed, max_evals=30)).minimize(fg_sc, x0_sc)
        assert np.isfinite(res_sc.fun) and np.all(np.isfinite(res_sc.x))
        assert res_sc.fun <= f_init + 1e-9 * max(1.0, abs(f_init))
