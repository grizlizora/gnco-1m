"""Distributed LPT ownership, subgroup rank mapping & DTensor routing."""

from __future__ import annotations

from typing import Any

from gnco_1m.adapters.distributed_gram import extract_1d_shard_spec, stochastic_dist_gram_step
from gnco_1m.fused.stochastic_quant import stochastic_quant_step
from gnco_1m.fused.stochastic_torch import stochastic_torch_step
from gnco_1m.fused.torch_step_math import torch

__all__ = [
    "all_grads_finite_consensus", "assign_param_owners", "dtensor_stochastic_step",
    "get_dist_info", "global_rank", "is_dtensor",
]


def global_rank(group: Any, local_rank: int) -> int:
    """Maps a subgroup-local rank to its global rank for dist.reduce/broadcast src/dst."""
    if group is None or torch is None:
        return local_rank
    import torch.distributed as dist

    return int(dist.get_global_rank(group, local_rank))


def get_dist_info(group: Any = None) -> tuple[bool, int, int]:
    """Returns (initialized, rank, world_size) without failing when uninitialized."""
    if torch is None:
        return False, 0, 1
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return False, 0, 1
    return True, int(dist.get_rank(group=group)), int(dist.get_world_size(group=group))


def is_dtensor(t: Any) -> bool:
    """Lazy check for torch.distributed.tensor.DTensor."""
    if torch is None:
        return False
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(t, DTensor)


def assign_param_owners(params: list[Any], world_size: int) -> list[int]:
    """Deterministic LPT greedy bin-packing sorted by (-numel, idx) for balanced VRAM & FLOPs."""
    if world_size <= 1:
        return [0] * len(params)
    order = sorted(range(len(params)), key=lambda i: (-int(params[i].numel()), i))
    loads, owners = [0] * world_size, [0] * len(params)
    for idx in order:
        rank = min(range(world_size), key=lambda r: (loads[r], r))
        owners[idx], loads[rank] = rank, loads[rank] + int(params[idx].numel())
    return owners


def all_grads_finite_consensus(
    params: list[Any], group: Any, device: Any, local_ok: bool = True,
) -> bool:
    """Single 4-byte int32 all_reduce(MIN) consensus on pre-step approval and grad finiteness."""
    assert torch is not None
    import torch.distributed as dist

    ok = 1 if local_ok else 0
    if ok == 1:
        for p in params:
            g = getattr(p, "grad", None)
            if g is None:
                continue
            g_loc = getattr(g, "_local_tensor", g)
            if g_loc.numel() > 0 and not bool(torch.isfinite(g_loc).all()):
                ok = 0
                break
    flag = torch.tensor(ok, dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(int(flag.item()) == 1)


def dtensor_stochastic_step(
    param: Any, grad: Any, p_state: dict[str, Any], owner: int, rank: int, group: Any,
    lr: float, weight_decay: float, mode: str = "auto", state_quant: str = "fp32",
    seed: int = 42, strict_finite: bool = True,
) -> bool:
    """Adaptive DTensor step: 1D local (0 comm), 2D dist_gram (0 full_tensor), gather_owner, local."""
    assert torch is not None
    import torch.distributed as dist

    if mode not in ("auto", "dist_gram", "gather_owner", "local_fallback"):
        raise ValueError(f"unsupported dtensor_2d_mode: {mode!r}")

    def _run(p_t: Any, g_t: Any, n_ov: int | None = None) -> None:
        if state_quant == "int8":
            stochastic_quant_step(p_t, g_t, p_state, lr=lr, weight_decay=weight_decay, seed=seed, numel_override=n_ov)
        else:
            stochastic_torch_step(p_t, g_t, p_state, lr=lr, weight_decay=weight_decay, numel_override=n_ov)

    if param.ndim == 1:
        g_loc = grad._local_tensor
        if strict_finite or g_loc.numel() == 0 or bool(torch.isfinite(g_loc).all()):
            _run(param._local_tensor, g_loc, n_ov=int(param.numel()))
        return True
    spec = extract_1d_shard_spec(param)
    if spec is not None:
        s_dim, pg, (r_g, c_g) = spec
        g_dim = r_g if s_dim == 1 else c_g
        if mode == "dist_gram" or (mode == "auto" and g_dim * g_dim <= max(r_g * c_g, 16384 * 16384)):
            stochastic_dist_gram_step(
                param, grad, p_state, s_dim, pg, (r_g, c_g), lr=lr, weight_decay=weight_decay,
                state_quant=state_quant, seed=seed, strict_finite=strict_finite,
            )
            return True
    if mode in ("auto", "gather_owner"):
        from torch.distributed.tensor import distribute_tensor

        with torch.no_grad():
            g_full, p_full = grad.detach().full_tensor(), param.detach().full_tensor().clone()
        if rank == owner and (strict_finite or bool(torch.isfinite(g_full).all())):
            _run(p_full, g_full)
        dist.broadcast(p_full, src=global_rank(group, owner), group=group)
        resharded = distribute_tensor(p_full, param.device_mesh, param.placements)
        with torch.no_grad():
            param._local_tensor.copy_(resharded._local_tensor)
        return True
    g_loc = grad._local_tensor
    if strict_finite or g_loc.numel() == 0 or bool(torch.isfinite(g_loc).all()):
        _run(param._local_tensor, g_loc, n_ov=int(param.numel()))
    return True
