"""Real stochastic mini-batch causal Transformer GPU/CPU benchmark (GNCO-1M vs AdamW vs Muon)."""

from __future__ import annotations

import copy
import time
from typing import Any

from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer
from gnco_1m.benchmarks.gpu_minigpt_model import (
    build_causal_gpt,
    make_markov_corpus,
    resolve_torch_device,
    slice_batch,
    sync_torch_device,
)
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused import HAS_TORCH, state_nbytes


def _muon_step(
    params: list[Any], buf: dict[int, Any], aux_opt: Any, lr_2d: float = 2e-2, weight_decay: float = 0.01,
) -> None:
    """Fair zero-sync Muon baseline (BF16 Tensor Core NS-5 on CUDA + decoupled weight decay)."""
    import torch

    aux_opt.step()
    with torch.no_grad():
        for p in params:
            if p.grad is None or p.ndim != 2:
                continue
            m = buf.setdefault(id(p), torch.zeros_like(p))
            m.mul_(0.95).add_(p.grad)
            tr = m.shape[0] > m.shape[1]
            x = m.T if tr else m
            x = x / torch.linalg.vector_norm(x).clamp_min(1e-12)
            use_bf16 = bool(p.is_cuda and p.dtype != torch.float64 and torch.cuda.is_bf16_supported())
            if use_bf16:
                x = x.to(torch.bfloat16)
            for _ in range(5):
                a = x @ x.T
                x = 3.4445 * x - 4.7750 * (a @ x) + 2.0315 * (a @ (a @ x))
            upd = x.T if tr else x
            if weight_decay > 0.0:
                p.mul_(1.0 - lr_2d * weight_decay)
            sc = -lr_2d * (max(1.0, p.shape[0] / p.shape[1]) ** 0.5)
            p.add_(upd if upd.dtype == p.dtype else upd.to(p.dtype), alpha=sc)


def run_mini_gpt_benchmark(device_str: str = "auto", seed: int = 42) -> dict[str, Any]:
    """Runs stochastic mini-batch causal Transformer benchmark: GNCO-1M vs AdamW vs Muon."""
    if not HAS_TORCH:
        return {"skipped": "torch_not_installed"}
    import torch
    import torch.nn.functional as F

    dev = resolve_torch_device(device_str)
    is_gpu = dev.type in ("cuda", "xpu")
    n_layers, d_model, n_heads, vocab = (4, 256, 4, 256) if is_gpu else (2, 64, 4, 256)
    seq_len, batch_size, steps = (64, 32, 120) if is_gpu else (32, 16, 40)
    torch.manual_seed(seed)
    all_toks = make_markov_corpus(131072 if is_gpu else 32768, vocab, seed).to(dev)
    split_n = int(all_toks.numel() * 0.8)
    tr_toks, va_toks = all_toks[:split_n], all_toks[split_n:]
    base_model = build_causal_gpt(vocab, d_model, n_heads, n_layers, seq_len).to(dev)
    n_params = sum(p.numel() for p in base_model.parameters())
    rng_b = torch.Generator().manual_seed(seed + 7)
    starts = [torch.randint(0, tr_toks.numel() - seq_len - 1, (batch_size,), generator=rng_b) for _ in range(steps)]
    va_starts = torch.arange(0, min(batch_size * seq_len, va_toks.numel() - seq_len - 1), seq_len)
    vx, vy = slice_batch(va_toks, va_starts, seq_len)

    def _eval_val(m: Any) -> float:
        with torch.no_grad():
            return float(F.cross_entropy(m(vx).reshape(-1, vocab), vy.reshape(-1)).item())

    init_val = round(_eval_val(base_model), 4)
    w_m = copy.deepcopy(base_model)
    wx, wy = slice_batch(tr_toks, starts[0], seq_len)
    w_loss: Any = F.cross_entropy(w_m(wx).reshape(-1, vocab), wy.reshape(-1))
    w_loss.backward()
    del w_m, wx, wy, w_loss
    results: dict[str, dict[str, float]] = {}
    for name in ("GNCO-1M", "GNCO-1M-INT8", "AdamW", "Muon"):
        model = copy.deepcopy(base_model)
        params = list(model.parameters())
        muon_buf: dict[int, Any] = {}
        opt: Any
        if name == "GNCO-1M":
            opt = GNCO1MTorchOptimizer(params, OptimizerConfig(seed=seed), lr=2e-2, weight_decay=0.01, stochastic=True)
        elif name == "GNCO-1M-INT8":
            opt = GNCO1MTorchOptimizer(
                params, OptimizerConfig(seed=seed), lr=2e-2, weight_decay=0.01, stochastic=True, state_quant="int8",
            )
        elif name == "AdamW":
            opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
        else:
            opt = torch.optim.AdamW([p for p in params if p.ndim != 2], lr=1e-3, weight_decay=0.01)
        sync_torch_device(dev)
        t0, last_loss = time.perf_counter(), None
        for s_idx in starts:
            bx, by = slice_batch(tr_toks, s_idx, seq_len)
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            loss: Any = F.cross_entropy(model(bx).reshape(-1, vocab), by.reshape(-1))
            loss.backward()
            last_loss = loss.detach()
            if name != "Muon":
                opt.step()
            else:
                _muon_step(params, muon_buf, opt)
        sync_torch_device(dev)
        ms = (time.perf_counter() - t0) * 1e3 / max(steps, 1)
        last_tr = float(last_loss.item()) if last_loss is not None else init_val
        st_bytes = state_nbytes(opt.state) + (state_nbytes(muon_buf) if name == "Muon" else 0)
        results[name] = {
            "init_val_loss": init_val, "final_train_loss": round(last_tr, 4),
            "final_val_loss": round(_eval_val(model), 4), "ms_per_step": round(ms, 3),
            "state_mb": round(st_bytes / (1024.0 * 1024.0), 4),
        }
    return {
        "device": str(dev), "n_params": n_params, "n_tokens": int(all_toks.numel()), "n_layers": n_layers,
        "d_model": d_model, "seq_len": seq_len, "batch_size": batch_size, "steps": steps,
        "stochastic_minibatch": True, "methods": results,
    }
