"""Official Moré-Garbow-Hillstrom (1981, ACM TOMS 566) 10 nonlinear least-squares definitions."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from gnco_1m.benchmarks.external_mgh_defs2 import (
    broyden_tridiag,
    lsq,
    penalty1,
    penalty2,
    trigonometric,
    variably_dim,
)
from gnco_1m.contracts import FloatArray


@dataclass(frozen=True)
class MghProblem:
    name: str
    dim: int
    x0: FloatArray
    fg: Callable[[FloatArray], tuple[float, FloatArray]]


def _helical_valley(x: FloatArray) -> tuple[float, FloatArray]:
    x1, x2, x3 = float(x[0]), float(x[1]), float(x[2])
    r2 = x1 * x1 + x2 * x2
    rho = math.sqrt(max(r2, 1e-30))
    theta = math.atan2(x2, x1) / (2.0 * math.pi)
    if x1 < 0.0 and x2 < 0.0:
        theta += 1.0
    r = np.array([10.0 * (x3 - 10.0 * theta), 10.0 * (rho - 1.0), x3], dtype=np.float64)
    c = 100.0 / (2.0 * math.pi * max(r2, 1e-30))
    jac = np.array([[c * x2, -c * x1, 10.0], [10.0 * x1 / rho, 10.0 * x2 / rho, 0.0], [0.0, 0.0, 1.0]])
    return lsq(r, jac)


def _powell_singular(x: FloatArray) -> tuple[float, FloatArray]:
    s5, s10 = math.sqrt(5.0), math.sqrt(10.0)
    r = np.array([x[0] + 10.0 * x[1], s5 * (x[2] - x[3]), (x[1] - 2.0 * x[2]) ** 2, s10 * (x[0] - x[3]) ** 2])
    jac = np.array([
        [1.0, 10.0, 0.0, 0.0], [0.0, 0.0, s5, -s5],
        [0.0, 2.0 * (x[1] - 2.0 * x[2]), -4.0 * (x[1] - 2.0 * x[2]), 0.0],
        [2.0 * s10 * (x[0] - x[3]), 0.0, 0.0, -2.0 * s10 * (x[0] - x[3])],
    ], dtype=np.float64)
    return lsq(r, jac)


def _wood(x: FloatArray) -> tuple[float, FloatArray]:
    s90, s10 = math.sqrt(90.0), math.sqrt(10.0)
    r = np.array([
        10.0 * (x[1] - x[0] ** 2), 1.0 - x[0], s90 * (x[3] - x[2] ** 2),
        1.0 - x[2], s10 * (x[1] + x[3] - 2.0), (x[1] - x[3]) / s10,
    ], dtype=np.float64)
    jac = np.array([
        [-20.0 * x[0], 10.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -2.0 * s90 * x[2], s90], [0.0, 0.0, -1.0, 0.0],
        [0.0, s10, 0.0, s10], [0.0, 1.0 / s10, 0.0, -1.0 / s10],
    ], dtype=np.float64)
    return lsq(r, jac)


def _brown_almost_linear(x: FloatArray) -> tuple[float, FloatArray]:
    n = x.shape[0]
    s, prod = float(np.sum(x)) - (n + 1.0), float(np.prod(x))
    r = np.empty(n, dtype=np.float64)
    r[:-1], r[-1] = x[:-1] + s, prod - 1.0
    jac = np.ones((n, n), dtype=np.float64)
    for i in range(n - 1):
        jac[i, i] = 2.0
    for j in range(n):
        jac[n - 1, j] = float(np.prod(np.delete(x, j)))
    return lsq(r, jac)


def _watson(x: FloatArray) -> tuple[float, FloatArray]:
    n, t = x.shape[0], np.arange(1, 30, dtype=np.float64) / 29.0
    r, jac = np.zeros(31, dtype=np.float64), np.zeros((31, n), dtype=np.float64)
    for i, ti in enumerate(t):
        p = np.array([ti**k for k in range(n)], dtype=np.float64)
        s1 = float(np.sum(np.arange(1, n) * x[1:] * p[:-1]))
        s2 = float(np.dot(x, p))
        r[i] = s1 - s2 * s2 - 1.0
        jac[i, 0], jac[i, 1:] = -2.0 * s2, np.arange(1, n) * p[:-1] - 2.0 * s2 * p[1:]
    r[29], r[30] = x[0], x[1] - x[0] * x[0] - 1.0
    jac[29, 0], jac[30, 0], jac[30, 1] = 1.0, -2.0 * x[0], 1.0
    return lsq(r, jac)


def get_mgh_problems() -> list[MghProblem]:
    """Returns 10 standard Moré-Garbow-Hillstrom (1981) problems with standard initial points."""
    return [
        MghProblem("mgh_helical_valley", 3, np.array([-1.0, 0.0, 0.0]), _helical_valley),
        MghProblem("mgh_powell_singular", 4, np.array([3.0, -1.0, 0.0, 1.0]), _powell_singular),
        MghProblem("mgh_wood", 4, np.array([-3.0, -1.0, -3.0, -1.0]), _wood),
        MghProblem("mgh_brown_almost_linear", 10, np.full(10, 0.5), _brown_almost_linear),
        MghProblem("mgh_watson", 6, np.zeros(6), _watson),
        MghProblem("mgh_penalty_1", 10, np.arange(1, 11, dtype=np.float64), penalty1),
        MghProblem("mgh_penalty_2", 4, np.full(4, 0.5), penalty2),
        MghProblem("mgh_variably_dimensioned", 10, 1.0 - np.arange(1, 11, dtype=np.float64) / 10.0, variably_dim),
        MghProblem("mgh_trigonometric", 10, np.full(10, 0.1), trigonometric),
        MghProblem("mgh_broyden_tridiagonal", 10, np.full(10, -1.0), broyden_tridiag),
    ]
