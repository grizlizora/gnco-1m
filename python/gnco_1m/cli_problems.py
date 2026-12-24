"""JSON problem builder for `gnco-1m optimize` CLI (split from cli.py for K1 <= 135L)."""

from __future__ import annotations

from typing import Any

import numpy as np

from gnco_1m.benchmarks.transforms import make_honest_transform
from gnco_1m.contracts import FloatArray, validate_vector


def build_cli_problem(spec: dict[str, Any], seed: int) -> tuple[
    FloatArray, Any, tuple[FloatArray, FloatArray, FloatArray] | None
]:
    """Builds a deterministic (x0, fun_and_grad, optional quad_quartic cert tuple) from JSON spec."""
    kind = str(spec.get("problem", "quadratic_quartic"))
    x0 = validate_vector(np.asarray(spec["x0"], dtype=np.float64), name="x0")
    d = x0.shape[0]
    if kind == "quadratic_quartic":
        a = validate_vector(np.asarray(spec.get("quad_diag", np.ones(d)), dtype=np.float64), d)
        b = validate_vector(np.asarray(spec.get("linear_b", np.zeros(d)), dtype=np.float64), d)
        c = validate_vector(np.asarray(spec.get("quartic_c", np.ones(d)), dtype=np.float64), d)

        def fg_qq(x: FloatArray) -> tuple[float, FloatArray]:
            f = float(np.sum(0.5 * a * x**2 + b * x + 0.25 * c * x**4))
            return f, np.ascontiguousarray(a * x + b + c * (x**3), dtype=np.float64)

        return x0, fg_qq, (a, b, c)
    tf = make_honest_transform(d, seed=int(spec.get("seed", seed)))
    if kind == "shifted_rastrigin":
        def fg_rast(x: FloatArray) -> tuple[float, FloatArray]:
            z = tf.to_local(x)
            f = float(10.0 * d + np.sum(z**2 - 10.0 * np.cos(2.0 * np.pi * z)))
            return f, tf.pullback_grad(2.0 * z + 20.0 * np.pi * np.sin(2.0 * np.pi * z))

        return x0, fg_rast, None
    if kind == "shifted_rosenbrock":
        def fg_rosen(x: FloatArray) -> tuple[float, FloatArray]:
            z = tf.to_local(x) + 1.0
            t1, t2 = z[1:] - z[:-1] ** 2, 1.0 - z[:-1]
            g = np.zeros_like(z)
            g[:-1], g[1:] = -400.0 * z[:-1] * t1 - 2.0 * t2, 200.0 * t1
            return float(np.sum(100.0 * t1**2 + t2**2)), tf.pullback_grad(g)

        return x0, fg_rosen, None
    raise ValueError(f"unsupported problem kind: {kind}")
