"""Unit tests for zero-dependency ecosystem interop: anchor locks, active gate, lr_scale & hooks."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from gnco_1m import adapters as ad
from gnco_1m.adapters import ecosystem_interop as ei
from gnco_1m.contracts import OptimizerConfig

torch = pytest.importorskip("torch")
nn = torch.nn


def _fit_mse(opt: Any, pred_fn: Any, target: Any, n: int) -> float:
    for _ in range(n):
        opt.zero_grad()
        ((pred_fn() - target) ** 2).mean().backward()
        opt.step()
    return float(((pred_fn() - target) ** 2).mean().item())


def test_per_group_lr_wd_frozen_guard_and_batched_nan_safety() -> None:
    """Per-group lr/wd honored, frozen requires_grad=False untouched, batched NaN grad sanitized."""
    p_fast, p_slow = nn.Parameter(torch.ones((8, 8))), nn.Parameter(torch.ones((8, 8)))
    p_frozen = nn.Parameter(torch.ones((8, 8)), requires_grad=False)
    p_frozen.grad, p_fast.grad, p_slow.grad = torch.zeros((8, 8)), torch.full((8, 8), 0.5), torch.full((8, 8), 0.5)
    opt = ad.GNCO1MTorchOptimizer([{"params": [p_fast, p_frozen], "lr": 1e-1, "weight_decay": 0.1},
          {"params": [p_slow], "lr": 1e-2, "weight_decay": 0.0}], OptimizerConfig(seed=42), lr=2e-2, stochastic=True)
    opt.step()
    assert bool(torch.equal(p_frozen.detach(), torch.ones((8, 8))))
    assert float((p_fast.detach() - 1.0).abs().mean().item()) > 5.0 * float((p_slow.detach() - 1.0).abs().mean().item())
    p_fast.grad = torch.full((8, 8), float("nan"))
    opt.step()
    assert torch.isfinite(p_fast.detach()).all() and torch.isfinite(opt.state[p_fast]["stoch_state"].m).all()


def test_plain_mlp_and_lr_scale_without_explicit_lr() -> None:
    """Plain MLP 2D/1D decay split works; lr=None + fast_lr_scale=2.0 honors optimizer lr=1e-3."""
    torch.manual_seed(50)
    mlp = nn.Sequential(nn.Linear(12, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 4))
    groups = ad.gnco_param_groups(mlp, lr=2e-2, weight_decay=0.05)
    assert len(groups) == 2 and {g["weight_decay"] for g in groups} == {0.0, 0.05}
    opt = ad.GNCO1MTorchOptimizer(groups, OptimizerConfig(seed=42), stochastic=True)
    x, y = torch.randn((16, 12)), torch.randn((16, 4))
    l0 = float(((mlp(x) - y) ** 2).mean().item())
    assert _fit_mse(opt, lambda: mlp(x), y, 5) < l0

    mod = nn.Module()
    mod.register_parameter("w_base", nn.Parameter(torch.ones((16,))))
    mod.register_parameter("fast_a", nn.Parameter(torch.ones((16,))))
    sc_groups = ad.gnco_param_groups(mod, lr=None, weight_decay=0.0, fast_lr_scale=2.0)
    assert all("lr" not in g for g in sc_groups) and any(g.get("lr_scale") == 2.0 for g in sc_groups)
    opt_sc = ad.GNCO1MTorchOptimizer(sc_groups, OptimizerConfig(seed=42), lr=1e-3, stochastic=True)
    mod.w_base.grad = mod.fast_a.grad = torch.full((16,), 0.5)
    opt_sc.step()
    d_base, d_fast = float((mod.w_base.detach() - 1.0).abs().mean()), float((mod.fast_a.detach() - 1.0).abs().mean())
    assert 0.0 < d_base < 1e-3 and abs((d_fast / d_base) - 2.0) < 1e-4


def test_duck_typed_sheaf_anchor_lock_tensor_gate_and_freeze_phase2() -> None:
    """0-d bool tensor gate.active locks anchors with 0.0 drift; freeze_phase2 excludes Phase-2."""
    class CoWFastLinear(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.base_weight, self.base_bias = nn.Parameter(torch.randn((d, d)) * 0.2), nn.Parameter(torch.zeros(d))
            self._sha = hashlib.sha256(self.base_weight.detach().numpy().tobytes()).hexdigest()
            self.fast_a, self.fast_b = nn.Parameter(torch.randn((d, 4)) * 0.05), nn.Parameter(torch.zeros((4, d)))
            self.fast_bias, self.scale = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.ones(d))
        def verify_base_integrity(self) -> bool:
            return hashlib.sha256(self.base_weight.detach().numpy().tobytes()).hexdigest() == self._sha
        def forward(self, x: Any) -> Any:
            return x @ self.base_weight.T + self.base_bias + (x @ self.fast_a) @ self.fast_b + self.fast_bias

    class CausalSheafLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.grounder, self.regime_gate = nn.Module(), nn.Module()
            self.grounder.val_proj = nn.Linear(d, d, bias=False)
            self.regime_gate.register_buffer("active", torch.tensor(True))
            self.transition, self.scale, self.out_proj = CoWFastLinear(d), nn.Parameter(torch.ones(d)), nn.Linear(d, d)
        def gate_features(self, anchor: Any) -> Any:
            return self.grounder.val_proj(anchor) @ self.transition.base_weight.T

    torch.manual_seed(60)
    backbone, sheaf = nn.Linear(8, 8), CausalSheafLayer(8)
    handle = type("AttachedSheafHandle", (), {"model": backbone, "sheaf": sheaf})()
    assert ad.verify_immutable_anchors(handle) is True
    anchor = torch.randn((4, 8))
    feat0, bb0 = sheaf.gate_features(anchor).detach().clone(), backbone.weight.detach().clone()
    vp0 = sheaf.grounder.val_proj.weight.detach().clone()
    groups = ad.gnco_param_groups(handle, lr=2e-2, weight_decay=0.02, fast_lr_scale=2.0, respect_active_gate=True)
    opt = ad.GNCO1MTorchOptimizer(groups, OptimizerConfig(seed=42), lr=2e-2, stochastic=True)
    sup_x, sup_y = torch.randn((8, 8)), torch.randn((8, 8))
    l0 = float(((sheaf.transition(backbone(sup_x)) - sup_y) ** 2).mean().item())
    l1 = _fit_mse(opt, lambda: sheaf.transition(backbone(sup_x)), sup_y, 6)
    assert ad.verify_immutable_anchors(handle) is True and l1 < l0
    pairs = ((sheaf.grounder.val_proj.weight, vp0), (backbone.weight, bb0), (sheaf.gate_features(anchor), feat0))
    assert all(float((a.detach() - b).abs().max().item()) == 0.0 for a, b in pairs)

    p1_groups = ad.gnco_param_groups(sheaf, lr=1e-2, respect_active_gate=False, freeze_phase2=True)
    p1_ids = {id(p) for g in p1_groups for p in g["params"]}
    assert id(sheaf.grounder.val_proj.weight) in p1_ids and id(sheaf.out_proj.weight) in p1_ids
    excluded = (sheaf.transition.base_weight, sheaf.transition.base_bias, sheaf.transition.fast_a, sheaf.scale,
                sheaf.transition.fast_b, sheaf.transition.fast_bias, sheaf.transition.scale, sheaf.out_proj.bias)
    assert all(id(p) not in p1_ids for p in excluded)


def test_nullspace_post_hook_guards_veto_and_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """register_nullspace_post_hook enforces <1e-6 ortho, RuntimeError/TypeError guards & policy."""
    basis = torch.randn((3, 16), generator=torch.Generator().manual_seed(70))
    for rank1 in (True, False):
        p = nn.Parameter(torch.randn((8, 16), generator=torch.Generator().manual_seed(71)))
        p0 = p.detach().clone()
        opt = ad.GNCO1MTorchOptimizer([p], OptimizerConfig(seed=42), lr=5e-2, weight_decay=0.01, stochastic=True)
        h = ad.register_nullspace_post_hook(opt, p, basis)
        sc = torch.linspace(6.0, 0.2, 8).unsqueeze(1)
        for k in range(3):
            g1 = torch.ones((8, 1)) @ torch.randn((1, 16), generator=torch.Generator().manual_seed(72 + k))
            p.grad = g1 if rank1 else torch.randn((8, 16), generator=torch.Generator().manual_seed(80 + k)) * sc
            opt.step()
        h.remove()
        assert float(((p.detach() - p0) @ basis.T).abs().max().item()) < 1e-6

    p_veto = nn.Parameter(torch.randn((8, 16), generator=torch.Generator().manual_seed(90)))
    pv0, opt_v = p_veto.detach().clone(), ad.GNCO1MTorchOptimizer(
        [p_veto], OptimizerConfig(seed=42), lr=5e-2, stochastic=True, pre_step_hook=lambda _o, _l: False)
    ad.register_nullspace_post_hook(opt_v, p_veto, basis)
    p_veto.grad = torch.ones((8, 16))
    opt_v.step()
    assert opt_v.skipped_steps == 1 and float((p_veto.detach() - pv0).abs().max().item()) == 0.0
    with pytest.raises(TypeError, match="register_step_post_hook"):
        ad.register_nullspace_post_hook(object(), p_veto, basis)
    monkeypatch.setattr(ei, "torch", None)
    with pytest.raises(RuntimeError, match="PyTorch is not installed"):
        ad.register_nullspace_post_hook(opt_v, p_veto, basis)
    m_w, s_w = nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)
    s_w.register_parameter("w_u", nn.Parameter(torch.ones((4, 4))))
    wrap = type("WrapperHandle", (), {"model": m_w, "sheaf": s_w, "gnco_param_policy": lambda _s: {
        "model.weight": {"frozen": True}, "sheaf.weight": {"weight_decay": 0.25, "lr_scale": 3.0},
        "w_u": {"lr_scale": 4.0}}})()
    assert isinstance(wrap, ad.HasGncoParamPolicy)
    by_pid = {id(p): (g["weight_decay"], g["lr"]) for g in ad.gnco_param_groups(wrap, lr=1e-2, weight_decay=0.01)
              for p in g["params"]}
    assert id(m_w.weight) not in by_pid and by_pid[id(s_w.weight)] == (0.25, pytest.approx(3e-2))
    assert by_pid[id(s_w.w_u)] == (0.01, pytest.approx(4e-2))
