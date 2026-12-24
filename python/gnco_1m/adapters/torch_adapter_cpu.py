"""Helper for PyTorch adapter: 2D block-shape extraction and Rust CPU oracle fallback step."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused.spectral_device import apply_2d_spectral_blend_torch
from gnco_1m.fused.stochastic_quant import stochastic_quant_step
from gnco_1m.fused.stochastic_torch import stochastic_torch_step
from gnco_1m.fused.torch_kernel import torch_fused_step, torch_init_state
from gnco_1m.fused.torch_step_math import torch

__all__ = ["block_shape_for_ndim", "collect_dist_diagnostics", "owner_single_step", "rust_cpu_step"]


def block_shape_for_ndim(shape: tuple[int, ...]) -> list[tuple[int, int]] | None:
    """Extracts real 2D block shape (2D matrix or 4D conv -> (C_out, C_in*k_h*k_w)); None for 1D."""
    if len(shape) < 2:
        return None
    rows, cols = int(shape[0]), int(math.prod(shape[1:]))
    return [(rows, cols)] if (rows >= 2 and cols >= 2) else None


def rust_cpu_step(
    param: Any, grad: Any, p_state: dict[str, Any], loss_val: float, cfg: OptimizerConfig, is_t: bool,
) -> None:
    """Executes deterministic Rust CoreEngine step for rust_cpu backend or non-torch arrays."""
    ab = cfg.ablation
    if is_t:
        dev, dtype = param.device, param.dtype
        x_np = np.ascontiguousarray(param.detach().cpu().numpy().ravel(), dtype=np.float64)
        g_np = np.ascontiguousarray(grad.detach().cpu().numpy().ravel(), dtype=np.float64)
        b_shapes = block_shape_for_ndim(tuple(param.shape))
    else:
        x_np = np.ascontiguousarray(np.asarray(param.data, dtype=np.float64).ravel())
        g_np = np.ascontiguousarray(np.asarray(grad, dtype=np.float64).ravel())
        b_shapes = block_shape_for_ndim(tuple(np.asarray(param.data).shape))
    if "gnco_engine" not in p_state:
        p_state["gnco_engine"] = native.PyCoreEngine(
            x_np, cfg.eps_overhead, cfg.mantissa_bits, ab.chaos_filter, ab.energy_ledger,
            ab.phase_switcher, ab.credit_amortizer, ab.autodetector, b_shapes,
        )
    x_next = p_state["gnco_engine"].tell_and_step(loss_val, g_np)[0]
    if is_t:
        assert torch is not None
        with torch.no_grad():
            param.copy_(torch.as_tensor(x_next.reshape(param.shape), dtype=dtype, device=dev))
    else:
        param.data = x_next.reshape(param.data.shape)


def owner_single_step(
    param: Any, grad: Any, p_state: dict[str, Any], stochastic: bool,
    state_quant: str, lr: float, weight_decay: float, loss_val: float, seed: int,
) -> None:
    """Executes single owned param step for stochastic (fp32/int8) or deterministic fused path."""
    if stochastic:
        if state_quant == "int8":
            stochastic_quant_step(param, grad, p_state, lr=lr, weight_decay=weight_decay, seed=seed)
        else:
            stochastic_torch_step(param, grad, p_state, lr=lr, weight_decay=weight_decay)
        return
    if "fused_state" not in p_state:
        p_state["fused_state"] = torch_init_state(param)
        p_state["block_shapes"] = block_shape_for_ndim(tuple(param.shape))
    fst = p_state["fused_state"]
    s_act, esc_due = torch_fused_step(param, grad, loss_val, fst, seed)
    p_state["escape_poll_due"] = bool(esc_due)
    if p_state["block_shapes"]:
        p_state["last_tau_mat"] = apply_2d_spectral_blend_torch(param, s_act, fst, tuple(param.shape), seed)


def collect_dist_diagnostics(
    param_groups: list[dict[str, Any]], local_bytes: int, process_group: Any,
    dist_info: tuple[bool, int, int], owners_fn: Any,
) -> dict[str, float]:
    """On-demand 1-tensor all_reduce(SUM) returning local & global state memory diagnostics."""
    loc_b, (is_init, rank, ws) = float(local_bytes), dist_info
    all_p = [p for g in param_groups for p in g["params"] if getattr(p, "requires_grad", True)]
    owned, tot_b = float(sum(1 for o in owners_fn(all_p, ws) if o == rank)), loc_b
    if is_init and ws > 1 and torch is not None:
        import torch.distributed as dist

        if all_p:
            dev = getattr(all_p[0], "_local_tensor", all_p[0]).device
        elif dist.get_backend(process_group) == "nccl" and torch.cuda.is_available():
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            dev = torch.device("cpu")
        t = torch.tensor([loc_b], dtype=torch.float64, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=process_group)
        tot_b = float(t.item())
    return {
        "local_state_bytes": loc_b, "total_state_bytes": tot_b,
        "world_size": float(ws), "rank": float(rank), "owned_params": owned,
    }
