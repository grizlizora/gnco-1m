"""tests: batched bmm Remez-3 + _foreach parity, NaN isolation & 0-sync steps."""

from __future__ import annotations

import pytest

from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused import HAS_TORCH
from gnco_1m.fused.spectral_device import tau_mat_torch
from gnco_1m.fused.stochastic_torch import (
    polar_express_remez3_fast_torch,
    remez3_schedule_py,
    stochastic_torch_step,
)
from gnco_1m.fused.stochastic_torch_batch import (
    polar_express_remez3_batch_torch,
    stochastic_torch_group_step,
    tau_mat_batch_torch,
)


def _make_aniso_grad(shape: tuple[int, ...], gen: object) -> object:
    import torch

    g = torch.randn(shape, generator=gen, dtype=torch.float32)  # type: ignore[arg-type]
    if len(shape) >= 2:
        r = shape[0]
        scale = torch.linspace(5.0, 0.2, r).reshape((r,) + (1,) * (len(shape) - 1))
        g = g * scale
    return g


def test_batched_vs_scalar_35step_parity() -> None:
    """Parity across 35 steps (crossing step 1 & 32): tall+wide merged, square, B=1, 4D conv, 1D."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    gen = torch.Generator().manual_seed(201)
    shapes: list[tuple[int, ...]] = [
        (32, 16), (16, 32),  # tall + wide merged into one [2, 16, 32] bucket
        (16, 16), (16, 16),  # square bucket [2, 16, 16]
        (12, 20),            # B == 1 singleton
        (8, 3, 3, 3),        # 4D conv -> (8, 27)
        (16,), (32,),        # 1D vectors
    ]
    p_batch = [torch.nn.Parameter(torch.randn(s, generator=gen, dtype=torch.float32)) for s in shapes]
    p_scalar = [torch.nn.Parameter(p.detach().clone()) for p in p_batch]
    st_batch: dict[object, dict[str, object]] = {}
    st_scalar: dict[object, dict[str, object]] = {}

    for _step in range(35):
        grads = [_make_aniso_grad(s, gen) for s in shapes]
        for pb, ps, g in zip(p_batch, p_scalar, grads, strict=True):
            pb.grad = g.clone()  # type: ignore[attr-defined]
            ps.grad = g.clone()  # type: ignore[attr-defined]
        stochastic_torch_group_step(p_batch, st_batch, lr=2e-2, weight_decay=0.01)
        for ps in p_scalar:
            stochastic_torch_step(ps, ps.grad, st_scalar.setdefault(ps, {}), lr=2e-2, weight_decay=0.01)

    for pb, ps in zip(p_batch, p_scalar, strict=True):
        diff = float((pb.detach() - ps.detach()).abs().max().item())
        assert diff < 1e-5, f"shape={tuple(pb.shape)} max_diff={diff}"


def test_per_slice_chaos_nan_inf_subnormal_overflow_isolation() -> None:
    """Clean slice untouched (<1e-6); NaN/±Inf/zero/subnormal -> 0.0; 1e25 finite orthonormal."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    gen = torch.Generator().manual_seed(202)
    u = float(torch.finfo(torch.float32).eps)
    clean = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    clean = clean * torch.linspace(6.0, 0.2, 8).unsqueeze(1)
    s_nan = clean.clone()
    s_nan[0, 0] = float("nan")
    s_pinf = clean.clone()
    s_pinf[1, 2] = float("inf")
    s_ninf = clean.clone()
    s_ninf[2, 3] = float("-inf")
    s_zero = torch.zeros_like(clean)
    s_sub = torch.full_like(clean, 1e-40)
    s_huge = clean * 1e25

    batch = torch.stack([clean, s_nan, s_pinf, s_ninf, s_zero, s_sub, s_huge], dim=0)
    taus = tau_mat_batch_torch(batch, u)
    assert bool(torch.isfinite(taus).all())
    assert abs(float(taus[0].item()) - tau_mat_torch(clean, u)) < 1e-6
    for idx in (1, 2, 3, 4, 5):
        assert float(taus[idx].item()) == 0.0
    assert abs(float(taus[6].item()) - tau_mat_torch(clean, u)) < 1e-5

    coeffs = remez3_schedule_py(8, tau_noise=0.1, k_iters=4, u=u, safety=1.0)
    q_b = polar_express_remez3_batch_torch(batch, coeffs, u=u, use_bf16=False)
    assert bool(torch.isfinite(q_b).all())
    q_ref = polar_express_remez3_fast_torch(clean, coeffs, u=u, use_bf16=False)
    assert float((q_b[0] - q_ref).abs().max().item()) < 1e-6
    for idx in (1, 2, 3, 4, 5):
        assert float(q_b[idx].abs().max().item()) == 0.0
    assert float((q_b[6] - q_ref).abs().max().item()) < 1e-5


def test_zero_sync_on_steps_2_to_31_and_single_sync_on_1_and_32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sync count is exactly 1 (.tolist) on step 1 & step 32, and 0 on steps 2..31."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    gen = torch.Generator().manual_seed(203)
    params = [
        torch.nn.Parameter(torch.randn(s, generator=gen, dtype=torch.float32))
        for s in ((16, 32), (32, 16), (16, 16), (16,))
    ]
    opt = GNCO1MTorchOptimizer(params, OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.01, stochastic=True)

    syncs = [0]
    orig_item, orig_tolist = torch.Tensor.item, torch.Tensor.tolist

    def _c_item(self: torch.Tensor) -> object:
        syncs[0] += 1
        return orig_item(self)

    def _c_tolist(self: torch.Tensor) -> object:
        syncs[0] += 1
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", _c_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _c_tolist)

    for step in range(1, 33):
        for p in params:
            p.grad = _make_aniso_grad(tuple(p.shape), gen)  # type: ignore[assignment]
        before = syncs[0]
        opt.step()
        delta = syncs[0] - before
        if step in (1, 32):
            assert delta == 1, f"step {step}: expected 1 sync, got {delta}"
        else:
            assert delta == 0, f"step {step}: expected 0 syncs, got {delta}"
