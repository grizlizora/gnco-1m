"""Tier 4 adversarial stress landscapes (Gaps 4, 5, real BF16 precision swamping, kappa=1e10)."""

from __future__ import annotations

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.benchmarks.landscapes import BenchmarkProblem
from gnco_1m.benchmarks.transforms import assert_honest_transform, make_honest_transform
from gnco_1m.contracts import FloatArray


def wide_vs_deep_trap(dim: int, seed: int) -> BenchmarkProblem:
    """Gap 4 trap: wide shallow basin (-1) vs narrow deep global basin (-5) in rotated space."""
    tf = make_honest_transform(dim, seed, shift_bound=1.0)
    assert_honest_transform(tf)
    x0 = tf.shift + np.random.default_rng(seed + 701).standard_normal(dim) * 0.5

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x)
        z0 = float(z[0])
        rest_sq = float(np.dot(z[1:], z[1:])) if dim > 1 else 0.0
        w_exp = np.exp(-((z0 + 2.0) ** 2) / 2.25)
        d_exp = np.exp(-((z0 - 2.0) ** 2) / 0.02)
        val = float(-1.0 * w_exp - 5.0 * d_exp + 0.05 * z0**2 + 0.5 * rest_sq)
        g_loc = np.zeros_like(z)
        g_loc[0] = (2.0 * (z0 + 2.0) / 2.25) * w_exp + (10.0 * (z0 - 2.0) / 0.02) * d_exp + 0.1 * z0
        if dim > 1:
            g_loc[1:] = z[1:]
        return val, tf.pullback_grad(g_loc)

    return BenchmarkProblem("adversarial_wide_vs_deep", dim, fg, x0, -4.8, tf)


def curved_hairpin_bridge(dim: int, seed: int) -> BenchmarkProblem:
    """Gap 5 trap: narrow curved sinusoidal valley with sharp bends where naive clipping stalls."""
    tf = make_honest_transform(dim, seed, shift_bound=1.0)
    assert_honest_transform(tf)
    x0 = tf.shift + np.random.default_rng(seed + 702).uniform(-1.5, 1.5, size=dim)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x)
        z0, z1 = float(z[0]), float(z[1]) if dim > 1 else 0.0
        ridge = z1 - np.sin(2.0 * z0)
        rest_sq = float(np.dot(z[2:], z[2:])) if dim > 2 else 0.0
        val = float(50.0 * ridge**2 + 0.5 * z0**2 + 0.5 * rest_sq)
        g_loc = np.zeros_like(z)
        g_loc[0] = -200.0 * ridge * np.cos(2.0 * z0) + z0
        if dim > 1:
            g_loc[1] = 100.0 * ridge
        if dim > 2:
            g_loc[2:] = z[2:]
        return val, tf.pullback_grad(g_loc)

    return BenchmarkProblem("adversarial_hairpin_bridge", dim, fg, x0, 0.0, tf)


def bf16_swamping_trap(dim: int, seed: int) -> BenchmarkProblem:
    """Evaluates genuinely in BF16 precision (stochastic-rounded BF16 inputs/outputs + large offset)."""
    tf = make_honest_transform(dim, seed, shift_bound=1.0)
    assert_honest_transform(tf)
    x0 = np.random.default_rng(seed + 703).uniform(-2.0, 2.0, size=dim)
    offset = 1.0e5
    call_idx = [0]

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        call_idx[0] += 1
        # Quantize parameters and gradients to genuine BF16 precision (7 mantissa bits)
        x_bf16 = np.asarray(native.stochastic_round_bf16_vec(x, seed + call_idx[0]), dtype=np.float64)
        z = tf.to_local(x_bf16)
        raw_val = offset + 0.5 * float(native.pairwise_dot(z, z))
        val_bf16 = float(native.stochastic_round_bf16_vec(np.array([raw_val], dtype=np.float64), seed)[0])
        g_raw = native.stochastic_round_bf16_vec(tf.pullback_grad(z), seed + call_idx[0] + 7)
        return val_bf16, np.ascontiguousarray(g_raw, dtype=np.float64)

    return BenchmarkProblem("adversarial_bf16_swamping", dim, fg, x0, offset, tf)


def ill_conditioned_quadratic(dim: int, kappa: float, seed: int) -> BenchmarkProblem:
    """Shifted + rotated convex quadratic with extreme condition number kappa in [1e4, 1e12]."""
    tf = make_honest_transform(dim, seed, shift_bound=1.0)
    assert_honest_transform(tf)
    eigs = np.geomspace(1.0, kappa, dim)
    x0 = np.random.default_rng(seed + 704).standard_normal(dim)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x)
        return float(0.5 * np.sum(eigs * z**2)), tf.pullback_grad(eigs * z)

    return BenchmarkProblem(f"ill_cond_quad_k{kappa:.0e}", dim, fg, x0, 0.0, tf)


def strict_saddle_trap(dim: int, seed: int) -> BenchmarkProblem:
    """Shifted + rotated quartic saddle starting near an unstable saddle point."""
    tf = make_honest_transform(dim, seed, shift_bound=1.0)
    assert_honest_transform(tf)
    x0 = tf.shift + np.random.default_rng(seed + 705).standard_normal(dim) * 1e-3

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tf.to_local(x)
        return float(np.sum(0.25 * z**4 - 0.5 * z**2)) + 0.25 * dim, tf.pullback_grad(z**3 - z)

    return BenchmarkProblem("adversarial_strict_saddle", dim, fg, x0, 0.0, tf)
