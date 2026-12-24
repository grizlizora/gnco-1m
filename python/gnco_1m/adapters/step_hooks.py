"""Zero-overhead optimizer step hooks, atomic pre-step safety veto, and step telemetry."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from gnco_1m.fused.state_quant import QuantizedTensor, state_nbytes
from gnco_1m.fused.torch_step_math import torch

__all__ = [
    "PostStepHook", "PreStepHook", "StepTelemetry", "TelemetrySink",
    "collect_step_telemetry", "emit_step_hooks", "read_last_tau_mat", "reset_optimizer_state", "run_pre_step_hook",
]

_FUSED_ZERO_TENSORS = (
    "p", "g_prev", "s_prev", "s_prev2", "n_prev", "net_disp", "s_buf", "y_buf", "g_ss", "g_sy", "g_yy", "valid_mask",
)
_FUSED_SCALAR_RESETS: tuple[tuple[str, Any], ...] = (
    ("reservoir_b", 0.0), ("last_energy", 0.0), ("path_len", 0.0), ("win_steps", 0), ("has_n", False),
    ("head", 0), ("count", 0), ("f_prev", float("inf")), ("f_ref", 0.0), ("steps_since_escape", 0),
)


@dataclass(frozen=True, slots=True)
class StepTelemetry:
    """Snapshot of optimizer diagnostics emitted on demand after a step or veto."""

    step: int
    loss: float
    skipped: bool
    skipped_steps: int
    tau_mat_mean: float
    tau_mat_max: float
    escape_poll_due: bool
    state_bytes: int


@runtime_checkable
class PreStepHook(Protocol):
    """Optional pre-step safety/projection hook; returning False vetoes the entire step."""
    def __call__(self, optimizer: Any, loss: float) -> bool: ...


@runtime_checkable
class PostStepHook(Protocol):
    """Optional post-step hook (e.g. manifold retraction) invoked only on non-skipped steps."""
    def __call__(self, optimizer: Any, telemetry: StepTelemetry) -> None: ...


@runtime_checkable
class TelemetrySink(Protocol):
    """Optional telemetry consumer invoked after every step (including vetoed steps)."""
    def __call__(self, telemetry: StepTelemetry) -> None: ...


def collect_step_telemetry(optimizer: Any, loss_val: float, skipped: bool) -> StepTelemetry:
    """Aggregates tau_mat, escape status, and exact state_bytes from optimizer.state."""
    taus: list[float] = []
    esc_due = False
    state_map = getattr(optimizer, "state", {})
    for p_state in state_map.values():
        if not isinstance(p_state, dict):
            continue
        if "last_tau_mat" in p_state:
            taus.append(float(p_state["last_tau_mat"]))
        if p_state.get("escape_poll_due"):
            esc_due = True
    return StepTelemetry(
        step=int(getattr(optimizer, "step_count", 0)), loss=float(loss_val), skipped=bool(skipped),
        skipped_steps=int(getattr(optimizer, "skipped_steps", 0)),
        tau_mat_mean=(sum(taus) / float(len(taus))) if taus else 0.0,
        tau_mat_max=max(taus) if taus else 0.0, escape_poll_due=esc_due, state_bytes=state_nbytes(state_map),
    )


def run_pre_step_hook(optimizer: Any, loss_val: float) -> bool:
    """Executes optional pre_step_hook; returns True when absent or approved."""
    hook = getattr(optimizer, "pre_step_hook", None)
    return True if hook is None else bool(hook(optimizer, float(loss_val)))


def emit_step_hooks(optimizer: Any, loss_val: float, skipped: bool) -> None:
    """Emits post_step_hook and/or telemetry_sink with zero allocation when both are unused."""
    post = getattr(optimizer, "post_step_hook", None)
    sink = getattr(optimizer, "telemetry_sink", None)
    if (post is None or skipped) and sink is None:
        return
    telemetry = collect_step_telemetry(optimizer, loss_val, skipped)
    if post is not None and not skipped:
        post(optimizer, telemetry)
    if sink is not None:
        sink(telemetry)


def read_last_tau_mat(state_map: Any) -> float | None:
    """Zero-sync host-float max of last_tau_mat across optimizer state (None if unrecorded)."""
    best: float | None = None
    for p_state in state_map.values():
        if isinstance(p_state, dict):
            v = p_state.get("last_tau_mat")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                best = fv if best is None or fv > best else best
    return best


def _zero_buf(buf: Any) -> None:
    if isinstance(buf, QuantizedTensor):
        buf.zero_()
    elif buf is not None and hasattr(buf, "zero_"):
        with (torch.no_grad() if torch is not None else nullcontext()):
            buf.zero_()


def reset_optimizer_state(state_map: Any) -> None:
    """Safely zeros momentum/history buffers (FP32 or QuantizedTensor) and fused scalar ledgers."""
    for p_state in state_map.values():
        if not isinstance(p_state, dict):
            continue
        fst = p_state.get("fused_state")
        if fst is not None:
            for attr in _FUSED_ZERO_TENSORS:
                _zero_buf(getattr(fst, attr, None))
            for attr, val in _FUSED_SCALAR_RESETS:
                if hasattr(fst, attr):
                    setattr(fst, attr, val)
            if isinstance(getattr(fst, "order", None), list):
                fst.order.clear()
        sst = p_state.get("stoch_state")
        if sst is not None:
            _zero_buf(getattr(sst, "m", None))
            _zero_buf(getattr(sst, "v", None))
