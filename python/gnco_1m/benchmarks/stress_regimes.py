"""Honest shifted+rotated stress regimes R4 (multi-basin trap) & R5 (chaotic saddle)."""

from __future__ import annotations

import numpy as np

from gnco_1m.benchmarks.landscapes import BenchmarkProblem
from gnco_1m.benchmarks.transforms import assert_honest_transform, make_honest_transform
from gnco_1m.contracts import FloatArray


def deep_multi_basin_trap(dim: int = 12, seed: int = 42) -> BenchmarkProblem:
    """R4: Shifted+rotated asymmetric quartic double-well starting inside shallow local basin."""
    tr = make_honest_transform(dim, seed=seed + 404, shift_bound=1.5)
    assert_honest_transform(tr)
    # 1D: 0.36*(z^2-1)^2 - 0.205*z => local min z~-0.925 (f~+2.36), barrier (+4.32), global min z~+1.06 (-2.53).
    rng = np.random.default_rng(seed + 405)
    z_start = np.full(dim, -0.92, dtype=np.float64) + rng.uniform(-0.02, 0.02, size=dim)
    x0 = np.ascontiguousarray(tr.shift + tr.pullback_grad(z_start), dtype=np.float64)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tr.to_local(x)
        f = float(np.sum(0.36 * (z * z - 1.0) ** 2 - 0.205 * z))
        gz = 1.44 * z * (z * z - 1.0) - 0.205
        return f, np.ascontiguousarray(tr.pullback_grad(gz), dtype=np.float64)

    return BenchmarkProblem("R4_deep_multi_basin_trap", dim, fg, x0, -2.53 * (dim / 12.0), tr)


def chaotic_saddle_focus(dim: int = 12, seed: int = 42) -> BenchmarkProblem:
    """R5: Deterministic stateless shifted+rotated indefinite quartic saddle + chaotic cosine ripples."""
    tr = make_honest_transform(dim, seed=seed + 505, shift_bound=1.5)
    assert_honest_transform(tr)
    rng = np.random.default_rng(seed + 506)
    a = np.where(np.arange(dim) % 2 == 0, -2.0, 2.5).astype(np.float64)
    c = rng.uniform(0.8, 1.5, size=dim)
    omega = rng.uniform(40.0, 90.0, size=dim)
    z_start = rng.uniform(-0.08, 0.08, size=dim)
    x0 = np.ascontiguousarray(tr.shift + tr.pullback_grad(z_start), dtype=np.float64)

    def fg(x: FloatArray) -> tuple[float, FloatArray]:
        z = tr.to_local(x)
        f = float(np.sum(0.5 * a * z * z + 0.25 * c * (z**4) + 0.02 * (1.0 - np.cos(omega * z))))
        gz = a * z + c * (z**3) + 0.02 * omega * np.sin(omega * z)
        return f, np.ascontiguousarray(tr.pullback_grad(gz), dtype=np.float64)

    return BenchmarkProblem("R5_chaotic_saddle_focus", dim, fg, x0, float("-inf"), tr)
