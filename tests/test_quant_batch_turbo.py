"""Unit tests for batched INT8 GPU Turbo, persistent workspace, FTZ, deadband & outlier guards."""

from __future__ import annotations

import pytest

from gnco_1m.adapters import GNCO1MTorchOptimizer, StepTelemetry
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused.quant_guards import nan_fmax_amax, soft_clamp_outlier_split
from gnco_1m.fused.state_quant import QuantizedTensor, dequantize_sym_int8, quantize_sym_int8, state_nbytes
from gnco_1m.fused.stochastic_quant import stochastic_quant_step
from gnco_1m.fused.stochastic_quant_batch import _WORKSPACE_POOL, clear_quant_workspace, step_quant_stochastic_batch
from gnco_1m.fused.triton_quant import triton_quant_nesterov_2d, triton_quant_rms_1d

torch = pytest.importorskip("torch")


def test_quant_batch_parity_and_workspace_reuse() -> None:
    """step_quant_stochastic_batch matches single-tensor step & reuses pooled scratch buffers."""
    gen = torch.Generator().manual_seed(301)
    p_a1 = torch.nn.Parameter(torch.randn((64, 128), generator=gen))
    p_b1 = torch.nn.Parameter(torch.randn((128, 64), generator=gen))
    p_c1 = torch.nn.Parameter(torch.randn((4096,), generator=gen))
    p_s1 = torch.nn.Parameter(torch.randn((32,), generator=gen))
    p_a2, p_b2 = torch.nn.Parameter(p_a1.detach().clone()), torch.nn.Parameter(p_b1.detach().clone())
    p_c2, p_s2 = torch.nn.Parameter(p_c1.detach().clone()), torch.nn.Parameter(p_s1.detach().clone())

    st_batch: list[dict[str, object]] = [{}, {}, {}, {}]
    st_single: list[dict[str, object]] = [{}, {}, {}, {}]
    sc_r, sc_c = torch.linspace(5.0, 0.2, 64)[:, None], torch.linspace(5.0, 0.2, 128)[:, None]
    ptrs_step1: dict[tuple[int, str], int] = {}
    for k in range(3):
        ga, gb = torch.randn((64, 128), generator=gen) * sc_r, torch.randn((128, 64), generator=gen) * sc_c
        gc, gs = torch.randn((4096,), generator=gen), torch.randn((32,), generator=gen)
        step_quant_stochastic_batch(
            [(p_a1, ga, st_batch[0]), (p_b1, gb, st_batch[1]), (p_c1, gc, st_batch[2]), (p_s1, gs, st_batch[3])],
            lr=2e-2, weight_decay=0.01, seed=42,
        )
        for p2, g2, s2 in zip((p_a2, p_b2, p_c2, p_s2), (ga, gb, gc, gs), st_single, strict=True):
            stochastic_quant_step(p2, g2, s2, lr=2e-2, weight_decay=0.01, seed=42)
        if k == 0:
            ptrs_step1 = {key: int(buf.data_ptr()) for key, buf in _WORKSPACE_POOL.items() if "u2d_64x128" in key[1]}
        else:
            for key, ptr in ptrs_step1.items():
                assert int(_WORKSPACE_POOL[key].data_ptr()) == ptr

    assert ptrs_step1, "expected orientation-merged 64x128 workspace pool entry"
    for p1, p2 in ((p_a1, p_a2), (p_b1, p_b2), (p_c1, p_c2), (p_s1, p_s2)):
        assert float((p1.detach() - p2.detach()).abs().max().item()) < 2e-5
    clear_quant_workspace()
    assert len(_WORKSPACE_POOL) == 0


def test_subnormal_ftz_and_one_percent_deadband() -> None:
    """Subnormal 1e-42 gradients flush cleanly to zero; 1% deadband holds scale without clipping."""
    sub_g = torch.full((4096,), 1e-42, dtype=torch.float32)
    p = torch.ones((4096,), dtype=torch.float32)
    m_qt = quantize_sym_int8(torch.zeros((4096,), dtype=torch.float32), 1, 42)
    v_qt = QuantizedTensor(
        q=torch.zeros((16, 256), dtype=torch.uint8), scale=torch.zeros((16,), dtype=torch.float32),
        shape=(4096,), numel=4096, block_size=256, mode="sqrt_uint8",
    )
    m_qt, v_qt = triton_quant_rms_1d(p, sub_g, m_qt, v_qt, step_id=1, lr_1d=1e-2, weight_decay=0.0, seed=42)
    assert bool(torch.isfinite(p).all()) and float(m_qt.scale.max()) == 0.0 and float(v_qt.scale.max()) == 0.0

    g_init = torch.full((256,), 1.0, dtype=torch.float32)
    m2 = quantize_sym_int8(torch.zeros((256,), dtype=torch.float32), 1, 42)
    u_buf = torch.empty((256,), dtype=torch.float32)
    u_out, m2 = triton_quant_nesterov_2d(g_init, m2, step_id=1, seed=42, out=u_buf)
    assert int(u_out.data_ptr()) == int(u_buf.data_ptr())
    s_old = float(m2.scale[0].item())
    # Next m = 0.95 * 1.0 + 0.045 = 0.995 -> 0.5% below s_old=1.0 -> deadband keeps s_old exactly!
    _, m2 = triton_quant_nesterov_2d(torch.full((256,), 0.045), m2, step_id=2, seed=42, out=u_buf)
    assert float(m2.scale[0].item()) == s_old
    # Larger gradient exceeds s_old -> updates scale upward without clipping!
    _, m2 = triton_quant_nesterov_2d(torch.full((256,), 2.0), m2, step_id=3, seed=42, out=u_buf)
    assert float(m2.scale[0].item()) > s_old and float(dequantize_sym_int8(m2).max().item()) > 2.5
    # Non-contiguous `out` tensor is handled safely and receives the written result!
    nc_out = torch.empty((16, 16), dtype=torch.float32).T
    assert not nc_out.is_contiguous()
    m_nc = quantize_sym_int8(torch.zeros((16, 16)), 1, 42)
    u_nc, _ = triton_quant_nesterov_2d(torch.ones((16, 16)), m_nc, 1, 42, out=nc_out)
    assert u_nc is nc_out and float(nc_out.min().item()) > 1.0


def test_soft_clamp_outlier_split_and_nan_fmax() -> None:
    """0% Gaussian false triggers; triggers on sparse >12*Q95 outlier; nan_fmax propagates NaN."""
    for s in range(5):
        g = torch.randn((8192,), generator=torch.Generator().manual_seed(310 + s), dtype=torch.float32)
        xs, xo, trig = soft_clamp_outlier_split(g)
        assert not trig and float(xo.abs().max().item()) == 0.0 and bool(torch.equal(xs, g))

    spiked = torch.randn((8192,), generator=torch.Generator().manual_seed(320), dtype=torch.float32)
    spiked[17] = 100.0
    xs, xo, trig = soft_clamp_outlier_split(spiked)
    assert trig and float((xs + xo - spiked).abs().max().item()) < 1e-5 and float(xo[17].item()) > 90.0

    # Wide heavy tail (>2% above 2*Q95) must NOT trigger.
    dense_spike = torch.ones((1000,), dtype=torch.float32)
    dense_spike[:40] = 50.0
    _, _, trig_dense = soft_clamp_outlier_split(dense_spike)
    assert not trig_dense

    vec = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float32)
    assert bool(torch.isnan(nan_fmax_amax(vec)).item())
    mat = torch.tensor([[1.0, 2.0], [float("nan"), 5.0]], dtype=torch.float32)
    out = nan_fmax_amax(mat, dim=1)
    assert float(out[0].item()) == 2.0 and bool(torch.isnan(out[1]).item())


def test_torch_adapter_int8_batched_hooks_rollback_and_vram() -> None:
    """GNCO1MTorchOptimizer(state_quant='int8') preserves veto, telemetry, last_tau_mat, reset & VRAM."""
    gen = torch.Generator().manual_seed(330)
    w1 = torch.nn.Parameter(torch.randn((64, 128), generator=gen))
    w2 = torch.nn.Parameter(torch.randn((128, 64), generator=gen))
    b1 = torch.nn.Parameter(torch.randn((4096,), generator=gen))
    allow, tels = [True], []
    opt_q = GNCO1MTorchOptimizer(
        [w1, w2, b1], OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.01, stochastic=True,
        state_quant="int8", pre_step_hook=lambda _o, _l: allow[0], telemetry_sink=tels.append,
    )
    opt_fp = GNCO1MTorchOptimizer(
        [torch.nn.Parameter(w1.detach().clone()), torch.nn.Parameter(w2.detach().clone()),
         torch.nn.Parameter(b1.detach().clone())],
        OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.01, stochastic=True, state_quant="fp32",
    )
    assert opt_q.last_tau_mat is None
    w1.grad = torch.randn((64, 128), generator=gen) * torch.linspace(5.0, 0.2, 64)[:, None]
    w2.grad = torch.randn((128, 64), generator=gen) * torch.linspace(5.0, 0.2, 128)[:, None]
    b1.grad = torch.randn((4096,), generator=gen)
    for pf, g in zip(opt_fp.param_groups[0]["params"], (w1.grad, w2.grad, b1.grad), strict=True):
        pf.grad = g.clone()
    opt_q.step(lambda: 1.2)
    opt_fp.step(lambda: 1.2)
    assert isinstance(opt_q.last_tau_mat, float) and opt_q.last_tau_mat > 0.1
    assert state_nbytes(opt_q.state) / float(state_nbytes(opt_fp.state)) <= 0.28
    assert isinstance(tels[-1], StepTelemetry) and not tels[-1].skipped

    w1_snap, allow[0] = w1.detach().clone(), False
    opt_q.step(lambda: 9.0)
    assert opt_q.skipped_steps == 1 and bool(torch.equal(w1.detach(), w1_snap)) and tels[-1].skipped
    opt_q.reset_state()
    for p in (w1, w2, b1):
        st = opt_q.state[p]["stoch_state"]
        assert int(st.m.q.abs().max().item()) == 0 and float(st.m.scale.abs().max().item()) == 0.0
        if st.v is not None:
            assert int(st.v.q.abs().max().item()) == 0 and float(st.v.scale.abs().max().item()) == 0.0
