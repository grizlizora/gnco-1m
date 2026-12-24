"""Official Moré-Garbow-Hillstrom (1981) problems 6-10 (split for K1 <= 135L)."""

from __future__ import annotations

import math

import numpy as np

from gnco_1m.contracts import FloatArray


def lsq(r: np.ndarray, jac: np.ndarray) -> tuple[float, FloatArray]:
    """Sum of squared residuals f = ||r||^2 and analytic gradient g = 2 J^T r."""
    return float(np.dot(r, r)), np.ascontiguousarray(2.0 * (jac.T @ r), dtype=np.float64)


def penalty1(x: FloatArray) -> tuple[float, FloatArray]:
    n, sa = x.shape[0], math.sqrt(1e-5)
    r = np.empty(n + 1, dtype=np.float64)
    r[:n], r[n] = sa * (x - 1.0), float(np.dot(x, x)) - 0.25
    jac = np.zeros((n + 1, n), dtype=np.float64)
    np.fill_diagonal(jac[:n, :n], sa)
    jac[n, :] = 2.0 * x
    return lsq(r, jac)


def penalty2(x: FloatArray) -> tuple[float, FloatArray]:
    n, sa = x.shape[0], math.sqrt(1e-5)
    r, jac = np.zeros(2 * n, dtype=np.float64), np.zeros((2 * n, n), dtype=np.float64)
    r[0], jac[0, 0] = x[0] - 0.2, 1.0
    for i in range(1, n):
        yi = math.exp((i + 1) / 10.0) + math.exp(i / 10.0)
        e1, e2 = math.exp(min(x[i] / 10.0, 50.0)), math.exp(min(x[i - 1] / 10.0, 50.0))
        r[i] = sa * (e1 + e2 - yi)
        jac[i, i], jac[i, i - 1] = sa * 0.1 * e1, sa * 0.1 * e2
    for i in range(n, 2 * n - 1):
        j = i - n + 1
        ej = math.exp(min(x[j] / 10.0, 50.0))
        r[i], jac[i, j] = sa * (ej - math.exp(-0.1)), sa * 0.1 * ej
    w = np.arange(n, 0, -1, dtype=np.float64)
    r[2 * n - 1], jac[2 * n - 1, :] = float(np.dot(w, x * x)) - 1.0, 2.0 * w * x
    return lsq(r, jac)


def variably_dim(x: FloatArray) -> tuple[float, FloatArray]:
    n, j = x.shape[0], np.arange(1, x.shape[0] + 1, dtype=np.float64)
    s = float(np.dot(j, x - 1.0))
    r = np.empty(n + 2, dtype=np.float64)
    r[:n], r[n], r[n + 1] = x - 1.0, s, s * s
    jac = np.zeros((n + 2, n), dtype=np.float64)
    np.fill_diagonal(jac[:n, :n], 1.0)
    jac[n, :], jac[n + 1, :] = j, 2.0 * s * j
    return lsq(r, jac)


def trigonometric(x: FloatArray) -> tuple[float, FloatArray]:
    n, idx = x.shape[0], np.arange(1, x.shape[0] + 1, dtype=np.float64)
    cx, sx = np.cos(x), np.sin(x)
    r = n - float(np.sum(cx)) + idx * (1.0 - cx) - sx
    jac = np.tile(sx, (n, 1))
    jac[np.arange(n), np.arange(n)] += idx * sx - cx
    return lsq(r, jac)


def broyden_tridiag(x: FloatArray) -> tuple[float, FloatArray]:
    n = x.shape[0]
    xm = np.concatenate([[0.0], x[:-1]])
    xp = np.concatenate([x[1:], [0.0]])
    r = (3.0 - 2.0 * x) * x - xm - 2.0 * xp + 1.0
    jac = np.diag(3.0 - 4.0 * x)
    jac[np.arange(1, n), np.arange(n - 1)] = -1.0
    jac[np.arange(n - 1), np.arange(1, n)] = -2.0
    return lsq(r, jac)
