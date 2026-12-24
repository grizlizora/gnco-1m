"""SymPy analytical verification of core algebraic identities across Gaps 1, 2, 5, and 7 (L5)."""

from __future__ import annotations

import sympy as sp


def test_sympy_gap1_gauge_conservation_and_exact_tightness() -> None:
    """Verify sum d_m = 0 preserves f(x) identically and turns -inf into exact lower bound."""
    x, a, c, delta = sp.symbols("x a c delta", real=True, positive=True)
    # Indefinite quadratic -a*x^2/2 + c*x^4/4 with gauge transfer d1 = -a - delta, d2 = delta + a
    f1 = -sp.Rational(1, 2) * a * x**2
    f2 = sp.Rational(1, 4) * c * x**4
    f1_tilde = f1 - sp.Rational(1, 2) * (-a - delta) * x**2
    f2_tilde = f2 - sp.Rational(1, 2) * (a + delta) * x**2
    assert sp.simplify((f1_tilde + f2_tilde) - (f1 + f2)) == 0
    # Infimum of f2_tilde as delta -> 0+ matches exact minimum -a^2 / (4c)
    min_x_sq = (a + delta) / c
    l2 = sp.simplify(f2_tilde.subs(x**2, min_x_sq))
    assert sp.simplify(sp.limit(l2, delta, 0, dir="+") + a**2 / (4 * c)) == 0


def test_sympy_gap2_complexification_block_diagonal_hessian() -> None:
    """Verify u(x,y) = Re f(x+iy) has Hessian diag(f''(x), -f''(x)) at y=0 (minimum -> saddle)."""
    x, y = sp.symbols("x y", real=True)
    z = x + sp.I * y
    f_poly = sp.Rational(1, 4) * (z**2 - 1) ** 2
    u = sp.expand(sp.re(f_poly))
    hess = sp.hessian(u, (x, y)).subs(y, 0)
    f_xx = sp.diff(sp.Rational(1, 4) * (x**2 - 1) ** 2, x, 2)
    assert sp.simplify(hess - sp.diag(f_xx, -f_xx)) == sp.zeros(2, 2)


def test_sympy_gap5_frenet_parallel_transport_on_curved_arc() -> None:
    """Verify 4-dot Frenet-Serret formula equals +1 identically for any turning angle theta."""
    theta = sp.symbols("theta", real=True, positive=True)
    t1 = sp.Matrix([sp.cos(theta), sp.sin(theta)])
    t2 = sp.Matrix([sp.cos(2 * theta), sp.sin(2 * theta)])
    k1 = sp.Matrix([-sp.sin(theta), sp.cos(theta)])
    k2 = sp.Matrix([-sp.sin(2 * theta), sp.cos(2 * theta)])
    c = t1.dot(t2)
    tau = k1.dot(k2) - (t2.dot(k1) * t1.dot(k2)) / (1 + c)
    assert sp.simplify(sp.trigsimp(tau) - 1) == 0


def test_sympy_gap7_landau_cusp_exact_critical_field() -> None:
    """Verify V(q;h) = q^4/4 - q^2/2 - (2/(3*sqrt(3))) h q bifurcates at exactly |h| = 1."""
    q, h = sp.symbols("q h", real=True)
    alpha = sp.Rational(2, 3) / sp.sqrt(3)
    v_pot = sp.Rational(1, 4) * q**4 - sp.Rational(1, 2) * q**2 - alpha * h * q
    dv = sp.diff(v_pot, q)
    d2v = sp.diff(v_pot, q, 2)
    q_fold = sp.solve(d2v, q)  # +/- 1/sqrt(3)
    h_crit = [sp.simplify(sp.solve(dv.subs(q, qf), h)[0]) for qf in q_fold]
    assert set(h_crit) == {sp.Integer(-1), sp.Integer(1)}
