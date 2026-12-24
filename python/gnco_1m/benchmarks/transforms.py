"""O(d) zero-cheat orthogonal rotation (Householder products) and non-zero shift transforms (L4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, validate_vector


@dataclass(frozen=True)
class OrthogonalShiftTransform:
    """Strictly O(d)-memory orthogonal transform Q = H_k ... H_1 with non-zero shift x*."""

    dim: int
    shift: FloatArray
    householder_u: tuple[FloatArray, ...]
    seed: int

    def to_local(self, x: FloatArray) -> FloatArray:
        """Maps world coordinates x -> z = Q (x - shift) in O(k*d) with zero O(d^2) matrix."""
        z = validate_vector(x, expected_dim=self.dim, name="x") - self.shift
        for u in self.householder_u:
            z = z - 2.0 * float(native.pairwise_dot(u, z)) * u
        return np.ascontiguousarray(z, dtype=np.float64)

    def pullback_grad(self, g_local: FloatArray) -> FloatArray:
        """Exact adjoint gradient g_world = Q^T g_local in O(k*d)."""
        g = validate_vector(g_local, expected_dim=self.dim, name="g_local").copy()
        for u in reversed(self.householder_u):
            g = g - 2.0 * float(native.pairwise_dot(u, g)) * u
        return np.ascontiguousarray(g, dtype=np.float64)


def make_honest_transform(
    dim: int, seed: int, shift_bound: float = 2.0, n_reflections: int = 4
) -> OrthogonalShiftTransform:
    """Constructs a deterministic non-zero shift + non-trivial O(d) orthogonal rotation."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    rng = np.random.default_rng(seed ^ 0x517CC1B7)
    raw_shift = rng.uniform(-shift_bound, shift_bound, size=dim)
    # Guarantee shift is bounded away from zero (no accidental origin optimum cheat!).
    min_mag = 0.25 * shift_bound
    mask_small = np.abs(raw_shift) < min_mag
    raw_shift[mask_small] = np.where(raw_shift[mask_small] >= 0.0, min_mag, -min_mag)

    us: list[FloatArray] = []
    if dim > 1:
        for _ in range(max(1, n_reflections)):
            v = rng.standard_normal(dim)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                us.append(np.ascontiguousarray(v / nrm, dtype=np.float64))
    return OrthogonalShiftTransform(
        dim=dim,
        shift=np.ascontiguousarray(raw_shift, dtype=np.float64),
        householder_u=tuple(us),
        seed=seed,
    )


def assert_honest_transform(tf: OrthogonalShiftTransform) -> None:
    """Falsifiable U4 oracle verifying non-zero shift and genuine orthogonal rotation."""
    if float(np.linalg.norm(tf.shift)) <= 1e-6:
        raise AssertionError("rigged landscape: shift vector is zero")
    if tf.dim > 1:
        e0 = np.zeros(tf.dim, dtype=np.float64)
        e0[0] = 1.0
        q_e0 = tf.to_local(tf.shift + e0)
        if abs(float(np.linalg.norm(q_e0)) - 1.0) > 1e-10:
            raise AssertionError("transform is not orthogonal")
        if abs(float(q_e0[0]) - 1.0) < 1e-6:
            raise AssertionError("rigged landscape: rotation is identity")
