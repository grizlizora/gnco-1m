"""Strictly shifted + rotated canonical and physical non-convex landscapes (L4, K6)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from gnco_1m.benchmarks.transforms import (
    OrthogonalShiftTransform,
    assert_honest_transform,
    make_honest_transform,
)
from gnco_1m.contracts import FloatArray


@dataclass(frozen=True)
class BenchmarkProblem:
    """Typed non-convex benchmark with honest shift/rotation metadata and known f_opt."""
    name: str
    dim: int
    fun_and_grad: Callable[[FloatArray], tuple[float, FloatArray]]
    x0: FloatArray
    f_opt: float
    transform: OrthogonalShiftTransform | None
    block_shapes: tuple[tuple[int, int], ...] | None = None


def shifted_rotated_rastrigin(dim: int, seed: int) -> BenchmarkProblem:
    tf = make_honest_transform(dim, seed, shift_bound=1.5)
    assert_honest_transform(tf)
    rng = np.random.default_rng(seed + 101)
    x0 = rng.uniform(-3.0, 3.0, size=dim)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x)
        val = float(10.0 * dim + np.sum(z**2 - 10.0 * np.cos(2.0 * np.pi * z)))
        g_loc = 2.0 * z + 20.0 * np.pi * np.sin(2.0 * np.pi * z)
        return val, tf.pullback_grad(g_loc)

    return BenchmarkProblem("shifted_rotated_rastrigin", dim, fg, x0, 0.0, tf)


def shifted_rotated_rosenbrock(dim: int, seed: int) -> BenchmarkProblem:
    tf = make_honest_transform(dim, seed, shift_bound=1.0)
    assert_honest_transform(tf)
    rng = np.random.default_rng(seed + 202)
    x0 = rng.uniform(-2.0, 2.0, size=dim)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x) + 1.0
        t1 = z[1:] - z[:-1] ** 2
        t2 = 1.0 - z[:-1]
        val = float(np.sum(100.0 * t1**2 + t2**2))
        g_loc = np.zeros_like(z)
        g_loc[:-1] += -400.0 * z[:-1] * t1 - 2.0 * t2
        g_loc[1:] += 200.0 * t1
        return val, tf.pullback_grad(g_loc)

    return BenchmarkProblem("shifted_rotated_rosenbrock", dim, fg, x0, 0.0, tf)


def shifted_rotated_ackley(dim: int, seed: int) -> BenchmarkProblem:
    tf = make_honest_transform(dim, seed, shift_bound=2.0)
    assert_honest_transform(tf)
    x0 = np.random.default_rng(seed + 303).uniform(-4.0, 4.0, size=dim)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z, inv_d = tf.to_local(x), 1.0 / dim
        r = float(np.sqrt(inv_d * float(np.dot(z, z)) + 1e-16))
        c_mean = float(inv_d * np.sum(np.cos(2.0 * np.pi * z)))
        val = float(-20.0 * np.exp(-0.2 * r) - np.exp(c_mean) + 20.0 + np.e)
        g_loc = (4.0 * np.exp(-0.2 * r) * inv_d / r) * z + (
            2.0 * np.pi * inv_d * np.exp(c_mean)
        ) * np.sin(2.0 * np.pi * z)
        return val, tf.pullback_grad(g_loc)

    return BenchmarkProblem("shifted_rotated_ackley", dim, fg, x0, 0.0, tf)


def shifted_rotated_griewank(dim: int, seed: int) -> BenchmarkProblem:
    tf = make_honest_transform(dim, seed, shift_bound=2.0)
    assert_honest_transform(tf)
    x0 = np.random.default_rng(seed + 404).uniform(-5.0, 5.0, size=dim)
    inv_sqrt = 1.0 / np.sqrt(np.arange(1, dim + 1, dtype=np.float64))

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x)
        angles = z * inv_sqrt
        cos_v = np.cos(angles)
        prod = float(np.prod(cos_v))
        safe_cos = np.where(np.abs(cos_v) > 1e-12, cos_v, 1e-12)
        g_loc = z / 2000.0 + (prod / safe_cos) * np.sin(angles) * inv_sqrt
        return float(np.dot(z, z) / 4000.0 - prod + 1.0), tf.pullback_grad(g_loc)

    return BenchmarkProblem("shifted_rotated_griewank", dim, fg, x0, 0.0, tf)


def matrix_sensing_problem(n: int, rank: int, seed: int) -> BenchmarkProblem:
    """Symmetric matrix sensing h(X) = 0.25 * ||X X^T - U* U*^T||_F^2 (dim = n * rank)."""
    rng = np.random.default_rng(seed + 505)
    u_star = rng.standard_normal((n, rank))
    target, x0 = u_star @ u_star.T, rng.standard_normal(n * rank) * 0.25

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        xm = x.reshape(n, rank)
        res = xm @ xm.T - target
        return 0.25 * float(np.sum(res * res)), np.ascontiguousarray((res @ xm).ravel(), dtype=np.float64)

    return BenchmarkProblem("matrix_sensing", n * rank, fg, x0, 0.0, None, ((n, rank),))


_LJ_CAMBRIDGE_FOPT: dict[int, float] = {
    2: -1.0, 3: -3.0, 4: -6.0, 5: -9.103852, 6: -12.712062, 7: -16.505384, 8: -19.821489,
}


def lennard_jones_cluster(n_atoms: int, seed: int) -> BenchmarkProblem:
    """Cambridge Energy Landscape 3D Lennard-Jones cluster (exact known f_opt)."""
    x0 = np.random.default_rng(seed + 606).uniform(-1.5, 1.5, size=3 * n_atoms)
    f_opt = _LJ_CAMBRIDGE_FOPT.get(n_atoms, -4.0 * float(n_atoms))

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        pos = x.reshape(n_atoms, 3)
        diff = pos[:, None, :] - pos[None, :, :]
        r2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(r2, np.inf)
        inv2 = np.where(np.isfinite(r2), 1.0 / np.maximum(r2, 0.25), 0.0)
        inv6 = inv2**3
        coeff = 4.0 * (-12.0 * inv6 * inv6 + 6.0 * inv6) * inv2
        g = np.ascontiguousarray(np.sum(coeff[:, :, None] * diff, axis=1).ravel(), dtype=np.float64)
        return 2.0 * float(np.sum(inv6 * inv6 - inv6)), g

    return BenchmarkProblem("lennard_jones_cluster", 3 * n_atoms, fg, x0, f_opt, None)
