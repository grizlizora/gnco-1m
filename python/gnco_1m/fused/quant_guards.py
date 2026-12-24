"""Zero-regret quantization outlier split guard & NaN-propagating amax reduction."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.torch_step_math import torch

__all__ = ["nan_fmax_amax", "soft_clamp_outlier_split"]

_MIN_NORM = 1.17549435e-38
_MAX_SAMPLE = 4096
_MAX_TAIL_FRAC = 0.02


def nan_fmax_amax(x: Any, dim: int | tuple[int, ...] | None = None, keepdim: bool = False) -> Any:
    """Zero-sync NaN-propagating amax reduction matching IEEE nan_fmax semantics."""
    assert torch is not None, "PyTorch is not installed"
    mx = x.amax() if dim is None else x.amax(dim=dim, keepdim=keepdim)
    has_nan = torch.isnan(x).any() if dim is None else torch.isnan(x).any(dim=dim, keepdim=keepdim)
    return torch.where(has_nan, torch.full_like(mx, float("nan")), mx)


def soft_clamp_outlier_split(
    x: Any, q95_mult: float = 12.0, clamp_mult: float = 2.0,
) -> tuple[Any, Any, bool]:
    """Splits sparse extreme outliers only when max_abs > q95_mult * Q95 and tail_frac <= 0.02."""
    assert torch is not None, "PyTorch is not installed"
    flat = x.detach().reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return x, torch.zeros_like(x), False
    stride = max(1, n // _MAX_SAMPLE)
    sample = flat[::stride][:_MAX_SAMPLE].to(torch.float32).abs()
    sample = torch.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)
    q95 = float(torch.quantile(sample, 0.95).item())
    abs_all = flat.to(torch.float32).abs()
    fin_abs = torch.where(torch.isfinite(abs_all), abs_all, torch.zeros_like(abs_all))
    max_abs = float(nan_fmax_amax(fin_abs).item())
    if not (math.isfinite(q95) and math.isfinite(max_abs)) or q95 <= _MIN_NORM:
        return x, torch.zeros_like(x), False
    if max_abs <= float(q95_mult) * q95:
        return x, torch.zeros_like(x), False
    thr = float(clamp_mult) * q95
    tail_frac = float((fin_abs > thr).to(torch.float32).mean().item())
    if tail_frac > _MAX_TAIL_FRAC:
        return x, torch.zeros_like(x), False
    x_smooth = x.clamp(-thr, thr)
    x_outlier = x - x_smooth
    return x_smooth, x_outlier, True
