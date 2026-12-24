"""Unit tests for atomic pre-step safety veto, post-step retraction, telemetry & state reset."""

from __future__ import annotations

from typing import Any

import pytest

from gnco_1m.adapters import GNCO1MTorchOptimizer, StepTelemetry
from gnco_1m.adapters import step_hooks as sh
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused.state_quant import QuantizedTensor, quantize_sym_int8

torch = pytest.importorskip("torch")


def _aniso_skew(n: int, seed: int) -> Any:
    g = torch.randn((n, n), generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    s, d = 0.5 * (g - g.T), torch.linspace(5.0, 0.3, n)
    return 0.5 * (d.unsqueeze(1) * s + s * d.unsqueeze(0))


def test_hooks_zero_overhead_when_unused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default hooks=None never calls state_nbytes or allocates StepTelemetry."""
    def _forbid(*_a: object, **_k: object) -> int:
        raise AssertionError("state_nbytes must not be called when hooks are None")

    monkeypatch.setattr(sh, "state_nbytes", _forbid)
    p = torch.nn.Parameter(torch.randn((16, 16), generator=torch.Generator().manual_seed(1)))
    p.grad = torch.randn((16, 16), generator=torch.Generator().manual_seed(2))
    opt = GNCO1MTorchOptimizer([p], OptimizerConfig(seed=42), lr=2e-2, stochastic=True)
    opt.step()
    assert opt.step_count == 1 and opt.skipped_steps == 0


def test_cayley_skew_symmetry_preserved_by_remez3() -> None:
    """Skew-symmetric generator A stays skew under Remez-3; W = solve(I+A, I-A) stays orthogonal."""
    n = 16
    a_param = torch.nn.Parameter(_aniso_skew(n, 10) * 0.1)
    opt = GNCO1MTorchOptimizer([a_param], OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.0, stochastic=True)
    eye = torch.eye(n, dtype=torch.float32)
    for k in range(3):
        a_param.grad = _aniso_skew(n, 20 + k)
        opt.step()
    st = opt.state[a_param]["stoch_state"]
    assert opt.state[a_param]["last_tau_mat"] > 0.1
    assert float((st.m + st.m.T).abs().max().item()) < 1e-5
    assert float((a_param.detach() + a_param.detach().T).abs().max().item()) < 1e-5
    w_mat = torch.linalg.solve(eye + a_param.detach(), eye - a_param.detach())
    assert float((w_mat.T @ w_mat - eye).abs().max().item()) < 1e-5


def test_per_group_zero_wd_protects_householder_reflectors() -> None:
    """Group with weight_decay=0.0 protects Householder reflectors while linear weights decay."""
    refl = torch.nn.Parameter(torch.nn.functional.normalize(torch.ones((4, 16)), dim=-1))
    lin = torch.nn.Parameter(torch.ones((16, 16)))
    refl_init, lin_init = refl.detach().clone(), lin.detach().clone()
    groups = [{"params": [refl], "weight_decay": 0.0}, {"params": [lin], "weight_decay": 0.2}]
    opt = GNCO1MTorchOptimizer(groups, OptimizerConfig(seed=42), lr=5e-2, weight_decay=0.2, stochastic=True)
    refl.grad, lin.grad = torch.zeros_like(refl), torch.zeros_like(lin)
    opt.step()
    assert bool(torch.equal(refl.detach(), refl_init))
    assert float((lin.detach() - lin_init).abs().max().item()) > 1e-3


def test_atomic_pre_step_veto_and_telemetry() -> None:
    """Returning False from pre_step_hook leaves params, m, step untouched & emits skipped=True."""
    p = torch.nn.Parameter(torch.ones((8, 16)))
    allow, post_calls, sink_log = [True], [0], []
    opt = GNCO1MTorchOptimizer(
        [p], OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.1, stochastic=True,
        pre_step_hook=lambda _o, _l: allow[0],
        post_step_hook=lambda _o, _t: post_calls.__setitem__(0, post_calls[0] + 1),
        telemetry_sink=sink_log.append,
    )
    p.grad = torch.randn((8, 16), generator=torch.Generator().manual_seed(30))
    opt.step(lambda: 1.5)
    assert opt.step_count == 1 and opt.skipped_steps == 0 and post_calls[0] == 1
    p_snap, m_snap = p.detach().clone(), opt.state[p]["stoch_state"].m.clone()
    step_snap = opt.state[p]["stoch_state"].step
    allow[0] = False
    p.grad = torch.ones((8, 16)) * 9.0
    opt.step(lambda: 9.0)
    assert bool(torch.equal(p.detach(), p_snap)) and bool(torch.equal(opt.state[p]["stoch_state"].m, m_snap))
    assert opt.state[p]["stoch_state"].step == step_snap and opt.step_count == 1 and opt.skipped_steps == 1
    assert post_calls[0] == 1 and sink_log[-1].skipped is True and sink_log[-1].loss == 9.0


def test_pre_step_gradient_projection_and_post_step_retraction() -> None:
    """pre_step_hook blocks unsafe direction from st.m; post_step_hook retracts rows to unit norm."""
    raw_v = torch.randn((8, 16), generator=torch.Generator().manual_seed(40))
    v = torch.nn.Parameter(torch.nn.functional.normalize(raw_v, dim=-1))
    u_bad = torch.nn.functional.normalize(torch.randn((16,), generator=torch.Generator().manual_seed(41)), dim=0)
    tel_log: list[StepTelemetry] = []

    def _project_pre(_opt: object, _loss: float) -> bool:
        assert v.grad is not None
        v.grad.sub_((v.grad @ u_bad).unsqueeze(1) * u_bad.unsqueeze(0))
        return True

    def _retract_post(_opt: object, _tel: StepTelemetry) -> None:
        with torch.no_grad():
            v.div_(v.norm(dim=-1, keepdim=True).clamp_min(1e-12))

    opt = GNCO1MTorchOptimizer(
        [v], OptimizerConfig(seed=42), lr=2e-2, stochastic=True,
        pre_step_hook=_project_pre, post_step_hook=_retract_post, telemetry_sink=tel_log.append,
    )
    raw_g = torch.randn((8, 16), generator=torch.Generator().manual_seed(42)) * torch.linspace(6.0, 0.2, 8).unsqueeze(1)
    v.grad = raw_g + 5.0 * u_bad.unsqueeze(0)
    opt.step(lambda: 0.75)
    assert float((opt.state[v]["stoch_state"].m @ u_bad).abs().max().item()) < 1e-5
    assert float((v.detach().norm(dim=-1) - 1.0).abs().max().item()) < 1e-6
    tel = tel_log[-1]
    assert not tel.skipped and tel.tau_mat_mean > 0.0 and tel.tau_mat_max >= tel.tau_mat_mean and tel.state_bytes > 0


def test_last_tau_mat_and_int8_reset_state() -> None:
    """last_tau_mat is None before step and positive float after; reset_state & zero_ clear INT8/fused."""
    qt = quantize_sym_int8(torch.full((512,), 2.0), step_id=1, seed=42)
    assert float(qt.scale.abs().max().item()) > 0.0 and qt.zero_() is qt
    assert int(qt.q.abs().max().item()) == 0 and float(qt.scale.abs().max().item()) == 0.0

    p2d = torch.nn.Parameter(torch.randn((64, 64), generator=torch.Generator().manual_seed(51)))
    p1d = torch.nn.Parameter(torch.randn((4096,), generator=torch.Generator().manual_seed(52)))
    opt = GNCO1MTorchOptimizer([p2d, p1d], OptimizerConfig(seed=42), lr=2e-2, stochastic=True, state_quant="int8")
    assert opt.last_tau_mat is None
    g2d = torch.randn((64, 64), generator=torch.Generator().manual_seed(53))
    p2d.grad = g2d * torch.linspace(5.0, 0.2, 64).unsqueeze(1)
    p1d.grad = torch.randn((4096,), generator=torch.Generator().manual_seed(54))
    opt.step()
    tau = opt.last_tau_mat
    assert isinstance(tau, float) and tau > 0.0
    st2, st1 = opt.state[p2d]["stoch_state"], opt.state[p1d]["stoch_state"]
    assert all(isinstance(b, QuantizedTensor) for b in (st2.m, st1.m, st1.v))
    assert float(st1.m.scale.abs().max().item()) > 0.0 and float(st1.v.scale.abs().max().item()) > 0.0
    opt.reset_state()
    for buf in (st2.m, st1.m, st1.v):
        assert int(buf.q.abs().max().item()) == 0 and float(buf.scale.abs().max().item()) == 0.0

    pf = torch.nn.Parameter(torch.randn((16,), generator=torch.Generator().manual_seed(55)))
    opt_det = GNCO1MTorchOptimizer([pf], OptimizerConfig(seed=42), stochastic=False)
    pf.grad = torch.ones((16,))
    opt_det.step(lambda: 1.0)
    opt_det.reset_state()
    fst = opt_det.state[pf]["fused_state"]
    assert float(fst.p.abs().max().item()) == 0.0 and fst.count == 0 and fst.reservoir_b == 0.0
