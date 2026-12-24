"""Real PyTorch causal multi-head Transformer model & Markov corpus (split for K1 <= 135L)."""

from __future__ import annotations

from typing import Any


def make_markov_corpus(n_tokens: int, vocab: int, seed: int) -> Any:
    """Deterministic structured multi-order Markov/repeat byte corpus (non-trivial learnable entropy)."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    trans = torch.randint(0, vocab, (vocab, 4), generator=gen)
    toks = torch.empty(n_tokens, dtype=torch.long)
    toks[0], toks[1] = 1, 7
    for i in range(2, n_tokens):
        mode = int(torch.randint(0, 10, (1,), generator=gen).item())
        if mode < 6:
            toks[i] = trans[int(toks[i - 1]), int(toks[i - 2]) & 3]
        elif mode < 9:
            toks[i] = (int(toks[i - 1]) + int(toks[i - 2]) + 3) % vocab
        else:
            toks[i] = int(torch.randint(0, vocab, (1,), generator=gen).item())
    return toks


def build_causal_gpt(vocab: int, d_model: int, n_heads: int, n_layers: int, seq_len: int) -> Any:
    """Builds a Pre-LN causal multi-head self-attention Transformer (PyTorch SDPA)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.fc1 = nn.Linear(d_model, 4 * d_model, bias=False)
            self.fc2 = nn.Linear(4 * d_model, d_model, bias=False)

        def forward(self, x: Any) -> Any:
            b, t, c = x.shape
            q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
            q = q.view(b, t, n_heads, c // n_heads).transpose(1, 2)
            k = k.view(b, t, n_heads, c // n_heads).transpose(1, 2)
            v = v.view(b, t, n_heads, c // n_heads).transpose(1, 2)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(b, t, c)
            x = x + self.proj(att)
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    class _MiniGPT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok, self.pos = nn.Embedding(vocab, d_model), nn.Embedding(seq_len, d_model)
            self.blocks = nn.ModuleList([_Block() for _ in range(n_layers)])
            self.ln_f, self.head = nn.LayerNorm(d_model), nn.Linear(d_model, vocab, bias=False)
            for mod in self.modules():
                if isinstance(mod, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)

        def forward(self, idx: Any) -> Any:
            x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
            for blk in self.blocks:
                x = blk(x)
            return self.head(self.ln_f(x))

    return _MiniGPT()


def resolve_torch_device(device_str: str) -> Any:
    """Resolves auto/cuda/mps/xpu/privateuseone/cpu torch device with lazy DirectML support."""
    import torch

    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu:0")
        return torch.device("cpu")
    if device_str.startswith("privateuseone"):
        import torch_directml  # type: ignore[import-not-found]

        return torch_directml.device()
    return torch.device(device_str)


def sync_torch_device(dev: Any) -> None:
    """Synchronizes active CUDA/MPS/XPU stream for accurate wall-clock timing."""
    import torch

    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif dev.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def slice_batch(toks: Any, idx: Any, seq_len: int) -> tuple[Any, Any]:
    """Slices causal LM (input, target) mini-batch pairs."""
    import torch

    x = torch.stack([toks[i : i + seq_len] for i in idx.tolist()])
    y = torch.stack([toks[i + 1 : i + 1 + seq_len] for i in idx.tolist()])
    return x, y
