"""tests: MGH analytic gradients, external BBOB/UCI/MGH schemas & stochastic Mini-GPT."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gnco_1m.benchmarks.external_bbob import HAS_COCOEX, run_bbob_benchmark
from gnco_1m.benchmarks.external_mgh import run_mgh_benchmark
from gnco_1m.benchmarks.external_mgh_defs import get_mgh_problems
from gnco_1m.benchmarks.external_uci import HAS_SKLEARN, run_uci_benchmark
from gnco_1m.benchmarks.gpu_minigpt import run_mini_gpt_benchmark
from gnco_1m.fused import HAS_TORCH


def test_mgh_analytic_gradients_and_runner() -> None:
    """All 10 Moré-Garbow-Hillstrom analytic gradients match central FD (< 1e-5) & runner passes."""
    probs = get_mgh_problems()
    assert len(probs) == 10
    for p in probs:
        x = p.x0 + 0.13
        _, g = p.fg(x)
        g_fd = np.zeros_like(x)
        for i in range(p.dim):
            h = 1e-6 * max(1.0, abs(float(x[i])))
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            g_fd[i] = (p.fg(xp)[0] - p.fg(xm)[0]) / (2.0 * h)
        rel = float(np.linalg.norm(g - g_fd)) / max(float(np.linalg.norm(g_fd)), 1.0)
        assert rel < 1e-5, f"{p.name} gradient mismatch: {rel}"
    rep = run_mgh_benchmark(max_evals=40, seed=42)
    assert rep["zero_posthoc_offset"] is True and rep["total_functions"] == 10
    assert rep["gnco_rank1_wins"] >= 5


def test_external_bbob_and_uci_smoke() -> None:
    """BBOB (if cocoex installed) and UCI (if sklearn installed) run cleanly with valid schemas."""
    if not (HAS_COCOEX or HAS_SKLEARN):
        pytest.skip("requires cocoex or sklearn")
    if HAS_COCOEX:
        rep_b = run_bbob_benchmark(dim=2, n_instances=1, max_evals=20)
        assert rep_b["total_functions"] == 24 and rep_b["zero_posthoc_offset"] is True
        for row in rep_b["functions"]:
            assert math.isfinite(row["median_gap"]["GNCO-1M"])
    if HAS_SKLEARN:
        rep_u = run_uci_benchmark(n_seeds=1, max_evals=20)
        assert rep_u["zero_posthoc_offset"] is True and len(rep_u["datasets"]) == 2
        for ds in rep_u["datasets"]:
            g = ds["methods"]["GNCO-1M"]
            assert math.isfinite(g["train_loss_mean"]) and 50.0 <= g["test_acc_mean_pct"] <= 100.0


def test_stochastic_minigpt_smoke() -> None:
    """Real stochastic mini-batch causal Transformer runs cleanly with 100% finite losses."""
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    rep = run_mini_gpt_benchmark(device_str="cpu", seed=42)
    assert rep["stochastic_minibatch"] is True and rep["n_params"] > 100_000
    for name in ("GNCO-1M", "AdamW", "Muon"):
        m = rep["methods"][name]
        assert math.isfinite(m["final_train_loss"]) and math.isfinite(m["final_val_loss"])
        assert m["ms_per_step"] > 0.0
