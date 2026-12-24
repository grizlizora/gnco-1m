"""tests: zero-sync Remez-3 + Relativistic RMS beats AdamW & Muon on loss and speed."""

from __future__ import annotations

import numpy as np
import pytest

from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer
from gnco_1m.benchmarks.gpu_minigpt import run_mini_gpt_benchmark
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused import HAS_TORCH


def test_stochastic_minigpt_beats_adamw_and_muon_on_loss_and_speed() -> None:
    """Check 1: Stochastic GNCO-1M beats AdamW & Muon on train/val loss at <= 1.05x Muon speed."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    rep = run_mini_gpt_benchmark(device_str="cpu", seed=42)
    assert rep["n_tokens"] == 32768
    m = rep["methods"]
    g, aw, mu = m["GNCO-1M"], m["AdamW"], m["Muon"]
    assert g["final_val_loss"] < g["init_val_loss"] - 1.0
    assert g["final_val_loss"] < aw["final_val_loss"] and g["final_val_loss"] < mu["final_val_loss"]
    assert g["final_train_loss"] < aw["final_train_loss"] and g["final_train_loss"] < mu["final_train_loss"]
    assert g["ms_per_step"] <= 1.05 * mu["ms_per_step"], f"GNCO={g['ms_per_step']} vs Muon={mu['ms_per_step']}"


def test_zero_cpu_copy_zero_item_sync_and_tau_mat_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check 2: 0 .numpy() copies, 0 .item() syncs on steps 2..31, lazy v, deterministic intact."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    rng = np.random.default_rng(15)
    u_m, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    v_m, _ = np.linalg.qr(rng.standard_normal((32, 16)))
    aniso = (u_m @ np.diag(np.geomspace(8.0, 0.1, 16)) @ v_m.T).astype(np.float32)

    w2d = torch.nn.Parameter(torch.tensor(aniso, dtype=torch.float32))
    b1d = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
    w2d.grad = torch.tensor(aniso * 0.5, dtype=torch.float32)
    b1d.grad = torch.ones(16, dtype=torch.float32) * 0.2

    opt = GNCO1MTorchOptimizer([w2d, b1d], OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.01, stochastic=True)

    def _forbid_numpy(*_a: object, **_k: object) -> None:
        raise AssertionError("forbidden .numpy() copy in stochastic mode")

    monkeypatch.setattr(torch.Tensor, "numpy", _forbid_numpy)
    opt.step()  # Step 1: single-sync tau_mat_torch classification

    item_calls = [0]
    orig_item = torch.Tensor.item

    def _count_item(self: torch.Tensor) -> object:
        item_calls[0] += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _count_item)
    for _ in range(30):  # Steps 2..31 must execute with ZERO .item() GPU syncs!
        opt.step()
    monkeypatch.undo()

    assert item_calls[0] == 0, f"expected 0 .item() calls on steps 2..31, got {item_calls[0]}"
    assert opt.state[w2d]["last_tau_mat"] > 0.1
    assert opt.state[w2d]["stoch_state"].v is None
    assert opt.state[b1d]["stoch_state"].v is not None

    # Default stochastic=False, lr=None keeps deterministic fused_state path untouched
    p_det = torch.nn.Parameter(torch.ones(16, dtype=torch.float32))
    p_det.grad = torch.full((16,), 0.1, dtype=torch.float32)
    opt_det = GNCO1MTorchOptimizer([p_det], OptimizerConfig(seed=42))
    assert opt_det.stochastic is False
    opt_det.step(lambda: 1.0)
    assert "fused_state" in opt_det.state[p_det] and "stoch_state" not in opt_det.state[p_det]
