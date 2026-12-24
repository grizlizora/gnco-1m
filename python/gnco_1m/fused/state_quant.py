"""Blockwise INT8 (m) + sqrt(v)-UINT8 (v) quantized optimizer states with Philox SR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gnco_1m.fused.torch_step_math import torch

__all__ = ["QuantizedTensor", "dequantize_sqrt_uint8", "dequantize_sym_int8",
           "quantize_sqrt_uint8", "quantize_sym_int8", "state_nbytes"]

_MIN_NORM, _MAX_VAL = 1.17549435e-38, 1.0e30
_MASK32, _PHILOX_MUL, _PHILOX_W = 0xFFFFFFFF, 0x5BD1E995, 0x7F4A7C15


@dataclass
class QuantizedTensor:
    """Blockwise quantized optimizer state (sym_int8 or sqrt_uint8) with FP32 per-block scale."""

    q: Any
    scale: Any
    shape: tuple[int, ...]
    numel: int
    block_size: int = 256
    mode: str = "sym_int8"

    def nbytes(self) -> int:
        return int(self.q.numel() * self.q.element_size() + self.scale.numel() * self.scale.element_size())

    def zero_(self) -> QuantizedTensor:
        if torch is not None:
            with torch.no_grad():
                self.q.zero_()
                self.scale.zero_()
        else:
            self.q.zero_()
            self.scale.zero_()
        return self


def _philox_u24(n: int, device: Any, step_id: int, seed: int, salt: int) -> Any:
    """Deterministic stateless 4-round Philox 24-bit uniform in [0, 1) (zero signed int64 overflow)."""
    assert torch is not None
    c0 = torch.arange(n, device=device, dtype=torch.int64) & _MASK32
    c1 = (((int(step_id) & _MASK32) * _PHILOX_W + (int(salt) & _MASK32) * _PHILOX_MUL) & _MASK32)
    k0 = int(seed) & _MASK32
    for _ in range(4):
        prod = c0 * _PHILOX_MUL
        hi, lo = (prod >> 32) & _MASK32, prod & _MASK32
        c0, c1 = (hi ^ c1 ^ k0) & _MASK32, lo
        k0 = (k0 + _PHILOX_W) & _MASK32
    return (c0 & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


def _pad_blocks(flat: Any, block_size: int) -> tuple[Any, int]:
    assert torch is not None
    n = int(flat.numel())
    n_blocks = max(1, (n + block_size - 1) // block_size)
    pad = n_blocks * block_size - n
    if pad > 0:
        flat = torch.cat([flat, torch.zeros((pad,), device=flat.device, dtype=flat.dtype)], dim=0)
    return flat.reshape(n_blocks, block_size), n_blocks


def quantize_sym_int8(x: Any, step_id: int, seed: int, salt: int = 0, block_size: int = 256) -> QuantizedTensor:
    """Blockwise symmetric INT8 quantization with stochastic rounding & NaN/Inf/subnormal guards."""
    assert torch is not None
    shape, numel = tuple(x.shape), int(x.numel())
    flat = torch.nan_to_num(x.detach().reshape(-1).to(torch.float32), nan=0.0, posinf=_MAX_VAL, neginf=-_MAX_VAL)
    flat = flat.clamp(-_MAX_VAL, _MAX_VAL)
    blk, n_b = _pad_blocks(flat, block_size)
    s_b = blk.abs().amax(dim=1)
    valid = s_b > _MIN_NORM
    scale = torch.where(valid, s_b, torch.zeros_like(s_b))
    inv_scale = torch.where(valid, 127.0 / torch.where(valid, s_b, torch.ones_like(s_b)), torch.zeros_like(s_b))
    u = _philox_u24(n_b * block_size, flat.device, step_id, seed, salt).reshape(n_b, block_size)
    scaled = (blk * inv_scale.unsqueeze(1)).clamp(-127.0, 127.0)
    q = torch.floor(scaled + u).clamp(-127.0, 127.0).to(torch.int8)
    return QuantizedTensor(q=q, scale=scale, shape=shape, numel=numel, block_size=block_size, mode="sym_int8")


def dequantize_sym_int8(qt: QuantizedTensor, dtype: Any = None) -> Any:
    """Dequantizes a sym_int8 QuantizedTensor back to float32 (or target dtype) and original shape."""
    assert torch is not None
    dt = torch.float32 if dtype is None else dtype
    out = (qt.q.to(torch.float32) * (qt.scale.unsqueeze(1) * (1.0 / 127.0))).reshape(-1)[: qt.numel]
    return out.to(dt).reshape(qt.shape)


def quantize_sqrt_uint8(v: Any, step_id: int, seed: int, salt: int = 1, block_size: int = 256) -> QuantizedTensor:
    """Blockwise sqrt(v)-domain UINT8 quantization (8-decade dynamic range, strictly >= 0)."""
    assert torch is not None
    shape, numel = tuple(v.shape), int(v.numel())
    flat = torch.nan_to_num(v.detach().reshape(-1).to(torch.float32), nan=0.0, posinf=_MAX_VAL, neginf=0.0)
    r = torch.sqrt(flat.clamp(0.0, _MAX_VAL))
    blk, n_b = _pad_blocks(r, block_size)
    s_b = blk.amax(dim=1)
    valid = s_b > _MIN_NORM
    scale = torch.where(valid, s_b, torch.zeros_like(s_b))
    inv_scale = torch.where(valid, 255.0 / torch.where(valid, s_b, torch.ones_like(s_b)), torch.zeros_like(s_b))
    u = _philox_u24(n_b * block_size, flat.device, step_id, seed, salt).reshape(n_b, block_size)
    scaled = (blk * inv_scale.unsqueeze(1)).clamp(0.0, 255.0)
    q = torch.floor(scaled + u).clamp(0.0, 255.0).to(torch.uint8)
    return QuantizedTensor(q=q, scale=scale, shape=shape, numel=numel, block_size=block_size, mode="sqrt_uint8")


def dequantize_sqrt_uint8(qt: QuantizedTensor, dtype: Any = None) -> Any:
    """Dequantizes a sqrt_uint8 QuantizedTensor back to v = r_hat^2 >= 0."""
    assert torch is not None
    dt = torch.float32 if dtype is None else dtype
    r_hat = (qt.q.to(torch.float32) * (qt.scale.unsqueeze(1) * (1.0 / 255.0))).reshape(-1)[: qt.numel]
    return (r_hat * r_hat).to(dt).reshape(qt.shape)


def state_nbytes(obj: Any, _seen: set[int] | None = None) -> int:
    """Exact recursive byte counter for Tensor, QuantizedTensor, optimizer state dataclasses & dicts."""
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if obj is None or oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, QuantizedTensor):
        return obj.nbytes()
    if torch is not None and isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(state_nbytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(state_nbytes(v, seen) for v in obj)
    if hasattr(obj, "__dict__"):
        return sum(state_nbytes(v, seen) for v in vars(obj).values())
    return 0
