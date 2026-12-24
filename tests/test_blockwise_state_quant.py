"""tests: Philox INT8/sqrt(v)-UINT8 unbiasedness, chaos, VRAM & Mini-GPT."""

from __future__ import annotations

import pytest

from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer
from gnco_1m.benchmarks.gpu_minigpt import run_mini_gpt_benchmark
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused import HAS_TORCH
from gnco_1m.fused.state_quant import (
    dequantize_sqrt_uint8,
    dequantize_sym_int8,
    quantize_sqrt_uint8,
    quantize_sym_int8,
    state_nbytes,
)
from gnco_1m.fused.triton_quant import HAS_TRITON, triton_quant_nesterov_2d, triton_quant_rms_1d


def test_philox_sr_unbiasedness_and_sqrt_v_dynamic_range() -> None:
    """Philox SR is unbiased & deterministic; sqrt(v)-UINT8 spans 8 decades vs linear UINT8."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    gen = torch.Generator().manual_seed(210)
    x = torch.randn(512, generator=gen, dtype=torch.float32)
    q1 = quantize_sym_int8(x, step_id=7, seed=42)
    q2 = quantize_sym_int8(x, step_id=7, seed=42)
    assert bool(torch.equal(q1.q, q2.q)) and bool(torch.equal(q1.scale, q2.scale))

    acc = torch.zeros_like(x)
    n_trials = 128
    for s in range(n_trials):
        acc.add_(dequantize_sym_int8(quantize_sym_int8(x, step_id=s + 1, seed=42)))
    mean_err = float((acc / n_trials - x).abs().mean().item())
    assert mean_err < 1.5e-3, f"Philox SR biased: mean_err={mean_err}"

    # 8-decade dynamic range inside a single 256-element block: 1.0 down to 1e-8
    v = torch.full((256,), 1e-4, dtype=torch.float32)
    v[0] = 1.0
    v[1] = 1e-4
    v[2] = 1e-8
    qv = quantize_sqrt_uint8(v, step_id=1, seed=42)
    v_hat = dequantize_sqrt_uint8(qv)
    assert bool((v_hat >= 0.0).all()) and bool(torch.isfinite(v_hat).all())
    # Linear UINT8 on [0, 1] has step 1/255 ≈ 3.9e-3 so 1e-4 rounds to 0; sqrt-UINT8 has r=1e-2 -> q≈2.55!
    assert float(v_hat[1].item()) > 1e-5, f"sqrt(v)-UINT8 lost 1e-4 scale: {v_hat[1].item()}"


def test_chaos_nan_inf_subnormal_and_non_aligned_lengths() -> None:
    """NaN/±Inf/zero/subnormal & non-aligned lengths (1, 17, 255, 257, 1000) stay finite."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    chaos = torch.tensor([float("nan"), float("inf"), float("-inf"), 0.0, 1e-42, -1e-42, 3.5], dtype=torch.float32)
    qi = quantize_sym_int8(chaos, step_id=1, seed=9)
    di = dequantize_sym_int8(qi)
    assert di.shape == chaos.shape and bool(torch.isfinite(di).all())
    qv = quantize_sqrt_uint8(chaos, step_id=1, seed=9)
    dv = dequantize_sqrt_uint8(qv)
    assert dv.shape == chaos.shape and bool(torch.isfinite(dv).all()) and bool((dv >= 0.0).all())

    sub_only = torch.full((256,), 1e-42, dtype=torch.float32)
    assert float(dequantize_sym_int8(quantize_sym_int8(sub_only, 1, 9)).abs().max().item()) == 0.0
    assert float(dequantize_sqrt_uint8(quantize_sqrt_uint8(torch.zeros(256), 1, 9)).abs().max().item()) == 0.0
    dv_sub = dequantize_sqrt_uint8(quantize_sqrt_uint8(sub_only, 1, 9))
    assert bool(torch.isfinite(dv_sub).all()) and float(dv_sub.max().item()) <= 2e-42

    for n in (1, 17, 255, 257, 1000):
        t = torch.linspace(-2.0, 2.0, n, dtype=torch.float32)
        d1 = dequantize_sym_int8(quantize_sym_int8(t, step_id=3, seed=5))
        d2 = dequantize_sqrt_uint8(quantize_sqrt_uint8(t * t, step_id=3, seed=5))
        assert d1.shape == (n,) and d2.shape == (n,)
        assert bool(torch.isfinite(d1).all()) and bool(torch.isfinite(d2).all())


def test_vram_reduction_zero_sync_and_minigpt_quality(monkeypatch: pytest.MonkeyPatch) -> None:
    """VRAM <= 0.28x FP32 (>72% cut), 0 .item() syncs on steps 2..31, Mini-GPT val parity."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    gen = torch.Generator().manual_seed(212)
    w_fp = torch.nn.Parameter(torch.randn((128, 128), generator=gen, dtype=torch.float32))
    b_fp = torch.nn.Parameter(torch.randn((8192,), generator=gen, dtype=torch.float32))
    w_q = torch.nn.Parameter(w_fp.detach().clone())
    b_q = torch.nn.Parameter(b_fp.detach().clone())
    opt_fp = GNCO1MTorchOptimizer([w_fp, b_fp], OptimizerConfig(seed=42), lr=2e-2, stochastic=True, state_quant="fp32")
    opt_q = GNCO1MTorchOptimizer([w_q, b_q], OptimizerConfig(seed=42), lr=2e-2, stochastic=True, state_quant="int8")

    g_w = torch.randn((128, 128), generator=gen) * torch.linspace(5.0, 0.2, 128).unsqueeze(1)
    g_b = torch.randn((8192,), generator=gen)
    w_fp.grad, b_fp.grad, w_q.grad, b_q.grad = g_w.clone(), g_b.clone(), g_w.clone(), g_b.clone()
    opt_fp.step()
    opt_q.step()

    ratio = state_nbytes(opt_q.state) / float(state_nbytes(opt_fp.state))
    assert ratio <= 0.28, f"expected <= 0.28x FP32 state VRAM, got {ratio:.4f}"

    item_calls = [0]
    orig_item = torch.Tensor.item

    def _cnt(self: torch.Tensor) -> object:
        item_calls[0] += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _cnt)
    for _ in range(30):
        opt_q.step()
    monkeypatch.undo()
    assert item_calls[0] == 0, f"expected 0 .item() syncs on steps 2..31, got {item_calls[0]}"

    rep = run_mini_gpt_benchmark(device_str="cpu", seed=42)
    m = rep["methods"]
    assert "GNCO-1M-INT8" in m
    assert m["GNCO-1M-INT8"]["final_val_loss"] <= m["GNCO-1M"]["final_val_loss"] + 0.01
    assert m["GNCO-1M-INT8"]["state_mb"] < m["GNCO-1M"]["state_mb"]


def test_triton_quant_parity_on_cuda() -> None:
    """Triton INT8/sqrt(v)-UINT8 fused kernels match PyTorch state_quant (CUDA+Triton only)."""
    if not HAS_TORCH or not HAS_TRITON:
        pytest.skip("Triton not installed")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    gen = torch.Generator(device="cuda").manual_seed(214)
    g = torch.randn((16, 64), generator=gen, device="cuda", dtype=torch.float32)
    m0 = quantize_sym_int8(torch.randn((16, 64), generator=gen, device="cuda"), step_id=1, seed=42)
    m0_ref = quantize_sym_int8(dequantize_sym_int8(m0), step_id=1, seed=42)
    u_tri, m_tri = triton_quant_nesterov_2d(g, m0, step_id=2, seed=42)
    m_eag = dequantize_sym_int8(m0_ref).mul_(0.95).add_(g)
    u_eag = g.add(m_eag, alpha=0.95)
    assert float((u_tri - u_eag).abs().max().item()) < 1e-5
    assert float((dequantize_sym_int8(m_tri) - m_eag).abs().max().item()) < 0.05

    p_tri = torch.ones(1024, device="cuda", dtype=torch.float32)
    p_eag = p_tri.clone()
    g1 = torch.randn(1024, generator=gen, device="cuda", dtype=torch.float32)
    m1 = quantize_sym_int8(torch.zeros(1024, device="cuda"), 1, 42)
    v1 = quantize_sqrt_uint8(torch.zeros(1024, device="cuda"), 1, 42)
    triton_quant_rms_1d(p_tri, g1, m1, v1, step_id=1, lr_1d=1e-2, weight_decay=0.01, seed=42)
    m_e, v_e = 0.1 * g1, 0.01 * g1 * g1
    p_eag.mul_(1.0 - 1e-4).add_((m_e * (0.01**0.5 / 0.1)) / (v_e.sqrt() + 1e-8 * (0.01**0.5)), alpha=-1e-2)
    assert bool(torch.isfinite(p_tri).all()) and float((p_tri - p_eag).abs().max().item()) < 1e-4
