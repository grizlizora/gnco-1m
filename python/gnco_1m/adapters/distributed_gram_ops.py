""".1 helper: Distributed Gram primitives (shard spec, max-abs, tau_mat, Remez-3)."""

from __future__ import annotations

from typing import Any

from gnco_1m.fused.torch_step_math import torch

__all__ = [
    "_dist_max_abs_and_scale",
    "extract_1d_shard_spec",
    "polar_express_remez3_dist_torch",
    "tau_mat_dist_torch",
]


def extract_1d_shard_spec(param: Any) -> tuple[int, Any, tuple[int, int]] | None:
    """Detects 1D Shard(0)/Shard(1) 2D DTensor (incl. Replicate+Shard mesh) -> (shard_dim, pg, (R, C))."""
    if torch is None:
        return None
    try:
        from torch.distributed.tensor import DTensor, Replicate, Shard
    except ImportError:
        return None
    if not isinstance(param, DTensor) or param.ndim != 2:
        return None
    r_g, c_g = int(param.shape[0]), int(param.shape[1])
    if r_g < 2 or c_g < 2:
        return None
    shard_ax, shard_dim = -1, -1
    for ax, pl in enumerate(param.placements):
        if isinstance(pl, Shard):
            if shard_ax >= 0:
                return None
            shard_ax, shard_dim = ax, int(pl.dim) % 2
        elif not isinstance(pl, Replicate):
            return None
    return (shard_dim, param.device_mesh.get_group(shard_ax), (r_g, c_g)) if shard_ax >= 0 else None


def _dist_max_abs_and_scale(x_loc: Any, pg: Any, u: float) -> tuple[Any, Any]:
    """NaN/Inf/empty-shard-safe global max-abs reduction and normalization (overflow-proof to 1e38)."""
    assert torch is not None
    import torch.distributed as dist

    if x_loc.numel() == 0:
        gmax = torch.zeros((), device=x_loc.device, dtype=x_loc.dtype)
    else:
        abs_x = x_loc.abs()
        gmax = torch.where(torch.isfinite(abs_x), abs_x, torch.full_like(abs_x, float("inf"))).max().clone()
    dist.all_reduce(gmax, op=dist.ReduceOp.MAX, group=pg)
    valid = torch.isfinite(gmax) & (gmax > u)
    xs = torch.where(valid, x_loc / torch.where(valid, gmax, torch.ones_like(gmax)), torch.zeros_like(x_loc))
    return xs, valid


def tau_mat_dist_torch(
    x_loc_2d: Any, global_shape: tuple[int, int], shard_dim: int, pg: Any, u: float,
) -> float:
    """Exact zero-full_tensor() tau_mat via distributed Gram across all 4 (shard_dim, R<=C/R>C) cases."""
    assert torch is not None
    import torch.distributed as dist

    r_g, c_g = global_shape
    if r_g < 2 or c_g < 2:
        return 0.0
    xs, valid = _dist_max_abs_and_scale(x_loc_2d, pg, u)
    z0 = torch.zeros((), device=xs.device, dtype=xs.dtype)
    if shard_dim == 1:
        y = xs @ xs.T if xs.numel() > 0 else torch.zeros((r_g, r_g), device=xs.device, dtype=xs.dtype)
        dist.all_reduce(y, op=dist.ReduceOp.SUM, group=pg)
        if r_g <= c_g:
            diag_sq = (torch.diagonal(y) ** 2).sum()
        else:
            diag_sq = ((xs * xs).sum(dim=0) ** 2).sum() if xs.numel() > 0 else z0.clone()
            dist.all_reduce(diag_sq, op=dist.ReduceOp.SUM, group=pg)
    else:
        y = xs.T @ xs if xs.numel() > 0 else torch.zeros((c_g, c_g), device=xs.device, dtype=xs.dtype)
        dist.all_reduce(y, op=dist.ReduceOp.SUM, group=pg)
        if r_g > c_g:
            diag_sq = (torch.diagonal(y) ** 2).sum()
        else:
            diag_sq = ((xs * xs).sum(dim=1) ** 2).sum() if xs.numel() > 0 else z0.clone()
            dist.all_reduce(diag_sq, op=dist.ReduceOp.SUM, group=pg)
    tr_a, tr_a2 = torch.diagonal(y).sum(), (y * y).sum()
    ok = valid & torch.isfinite(tr_a) & torch.isfinite(tr_a2) & (tr_a > u) & (tr_a2 > u)
    tr_a_s, tr_a2_s, pf = tr_a.clamp(min=u), tr_a2.clamp(min=u), float(min(r_g, c_g))
    phi_rank = torch.clamp((pf / (pf - 1.0)) * (1.0 - tr_a2_s / (tr_a_s * tr_a_s)), 0.0, 1.0)
    phi_aniso = torch.sqrt(torch.clamp(1.0 - (tr_a_s * tr_a_s) / (pf * tr_a2_s), min=0.0))
    phi_coup = torch.sqrt(torch.clamp(1.0 - diag_sq / tr_a2_s, min=0.0))
    raw = torch.clamp((phi_rank * phi_aniso * phi_coup) ** (1.0 / 3.0), 0.0, 1.0)
    return float(torch.where(ok, raw, torch.zeros_like(raw)).item())


def polar_express_remez3_dist_torch(
    x_loc_2d: Any, shard_dim: int, pg: Any, coeffs: tuple[tuple[float, float], ...], u: float, use_bf16: bool = False,
) -> Any:
    """Exact 4-iter Remez-3 via distributed Gram all-reduce without ever materializing full_tensor()."""
    assert torch is not None
    import torch.distributed as dist

    xs, valid = _dist_max_abs_and_scale(x_loc_2d, pg, u)
    nrm_sq = (xs * xs).sum() if xs.numel() > 0 else torch.zeros((), device=xs.device, dtype=xs.dtype)
    dist.all_reduce(nrm_sq, op=dist.ReduceOp.SUM, group=pg)
    nrm = torch.sqrt(nrm_sq.clamp_min(0.0))
    ok = valid & torch.isfinite(nrm) & (nrm > u)
    den = torch.where(ok, nrm, torch.ones_like(nrm)) * (1.01 if use_bf16 else 1.0)
    x = torch.where(ok, xs / den, torch.zeros_like(xs))
    if use_bf16:
        x = x.to(torch.bfloat16)
    for ak, bk in coeffs:
        y = (x @ x.T) if shard_dim == 1 else (x.T @ x)
        dist.all_reduce(y, op=dist.ReduceOp.SUM, group=pg)
        x = torch.addmm(x, y, x, beta=ak, alpha=bk) if shard_dim == 1 else torch.addmm(x, x, y, beta=ak, alpha=bk)
    return x
