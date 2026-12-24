"""Wave 1 verification: numerical survival layer, contracts, and d=10^6 pairwise accuracy."""

from __future__ import annotations

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import OracleBudget, validate_vector


def test_pairwise_sum_accuracy_at_one_million_dim() -> None:
    d = 1_000_000
    val = 1.0 / 3.0
    xs = np.full(d, val, dtype=np.float64)
    result = native.pairwise_sum(xs)
    expected = d * val
    u_mach = native.u_mach_for_bits(53)
    rel_err = abs(result - expected) / abs(expected)
    assert rel_err <= 8.0 * u_mach


def test_pairwise_dot_matches_high_precision() -> None:
    rng = np.random.default_rng(7)
    a = rng.standard_normal(50_000)
    b = rng.standard_normal(50_000)
    res = native.pairwise_dot(a, b)
    ref = float(np.dot(a, b))
    assert np.isfinite(res)
    assert abs(res - ref) <= 1e-10 * max(1.0, abs(ref))


def test_stochastic_rounding_bf16_unbiased_and_deterministic() -> None:
    target = 1.0 + 2.0**-10
    xs = np.full(30_000, target, dtype=np.float64)
    r1 = np.asarray(native.stochastic_round_bf16_vec(xs, 12345), dtype=np.float64)
    r2 = np.asarray(native.stochastic_round_bf16_vec(xs, 12345), dtype=np.float64)
    assert np.array_equal(r1, r2)
    assert abs(float(np.mean(r1)) - target) < 2e-4


def test_contract_validators_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        validate_vector(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        validate_vector(np.array([1.0, np.inf]))
    with pytest.raises(ValueError):
        validate_vector(np.array([1.0, 2.0]), expected_dim=3)
    with pytest.raises(ValueError):
        native.pairwise_sum(np.array([1.0, float("nan")]))

    budget = OracleBudget(max_evals=5)
    budget.charge(func=3, grad=2)
    assert budget.remaining == 0
    with pytest.raises(RuntimeError):
        budget.charge(func=1)
