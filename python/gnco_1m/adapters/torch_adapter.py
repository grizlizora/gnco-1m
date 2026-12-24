"""PyTorch drop-in Optimizer: zero-CPU-copy fused MPS/CUDA/Triton/CPU + optional rust_cpu oracle."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from gnco_1m.adapters import step_hooks as _sh
from gnco_1m.adapters import torch_adapter_cpu as _cpu
from gnco_1m.adapters.step_hooks import PostStepHook, PreStepHook, TelemetrySink
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused.spectral_device import apply_2d_spectral_blend_torch
from gnco_1m.fused.stochastic_quant_batch import step_quant_stochastic_batch
from gnco_1m.fused.stochastic_torch_batch import stochastic_torch_group_step
from gnco_1m.fused.torch_kernel import torch_fused_step, torch_init_state
from gnco_1m.fused.triton_kernel import HAS_TRITON, triton_fused_step

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_BaseOptimizer: type[Any]
if _HAS_TORCH:
    import torch
    _BaseOptimizer = torch.optim.Optimizer
else:
    class _FallbackBase:
        def __init__(self, params: Iterable[Any], defaults: dict[str, Any]) -> None:
            self.param_groups = [{"params": list(params), **defaults}]
            self.state: dict[Any, dict[str, Any]] = {}

        def zero_grad(self) -> None:
            for group in self.param_groups:
                for p in group["params"]:
                    if getattr(p, "grad", None) is not None:
                        p.grad = np.zeros_like(p.grad)

    _BaseOptimizer = _FallbackBase


class GNCO1MTorchOptimizer(_BaseOptimizer):
    """Drop-in PyTorch optimizer: zero-CPU-copy deterministic/stochastic device path or rust_cpu."""

    def __init__(
        self, params: Iterable[Any], config: OptimizerConfig | None = None, backend: str = "auto",
        lr: float | None = None, weight_decay: float = 0.0, stochastic: bool = False,
        state_quant: str = "fp32", pre_step_hook: PreStepHook | None = None,
        post_step_hook: PostStepHook | None = None, telemetry_sink: TelemetrySink | None = None,
    ) -> None:
        if state_quant not in ("fp32", "int8"):
            raise ValueError(f"unsupported state_quant: {state_quant!r}")
        self.gnco_config, self.backend, self.state_quant = config or OptimizerConfig(), backend, state_quant
        self.stochastic = bool(stochastic or (lr is not None))
        self.lr, self.weight_decay = (2e-2 if lr is None else float(lr)), float(weight_decay)
        self.pre_step_hook, self.post_step_hook, self.telemetry_sink = pre_step_hook, post_step_hook, telemetry_sink
        self.step_count, self.skipped_steps = 0, 0
        defaults = {"eps_overhead": self.gnco_config.eps_overhead, "seed": self.gnco_config.seed,
                    "lr": self.lr, "weight_decay": self.weight_decay}
        p_list = list(params)
        all_t = _HAS_TORCH and bool(p_list) and all(
            isinstance(p, torch.Tensor)
            or (isinstance(p, dict) and all(isinstance(q, torch.Tensor) for q in p.get("params", ())))
            for p in p_list
        )
        if all_t or not _HAS_TORCH:
            super().__init__(p_list, defaults)
        else:
            self.defaults: dict[str, Any] = defaults
            self.state: Any = {}
            self.param_groups: list[dict[str, Any]] = [{"params": p_list, **defaults}]
            self._optimizer_step_pre_hooks: dict[int, Any] = {}
            self._optimizer_step_post_hooks: dict[int, Any] = {}

    @property
    def last_tau_mat(self) -> float | None:
        return _sh.read_last_tau_mat(self.state)

    def reset_state(self) -> None:
        _sh.reset_optimizer_state(self.state)

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss_obj = closure() if closure is not None else None
        loss_val = float(loss_obj.item() if hasattr(loss_obj, "item") else loss_obj) if loss_obj is not None else 0.0
        if not _sh.run_pre_step_hook(self, loss_val):
            self.skipped_steps += 1
            _sh.emit_step_hooks(self, loss_val, skipped=True)
            return loss_obj
        for group in self.param_groups:
            g_lr = float(group.get("lr", self.lr)) * float(group.get("lr_scale", 1.0))
            g_wd = float(group.get("weight_decay", self.weight_decay))
            trainable = [p for p in group["params"] if getattr(p, "requires_grad", True)]
            if self.stochastic and self.backend != "rust_cpu" and _HAS_TORCH:
                t_ps = [p for p in trainable if hasattr(p, "detach") and hasattr(p, "device")]
                if t_ps:
                    if self.state_quant == "int8":
                        q_ent = [
                            (p, p.grad, self.state.setdefault(p, {}))
                            for p in t_ps if getattr(p, "grad", None) is not None
                        ]
                        step_quant_stochastic_batch(q_ent, lr=g_lr, weight_decay=g_wd, seed=self.gnco_config.seed)
                    else:
                        stochastic_torch_group_step(t_ps, self.state, lr=g_lr, weight_decay=g_wd)
                if len(t_ps) == len(trainable):
                    continue
            for param in trainable:
                grad = getattr(param, "grad", None)
                if grad is None:
                    continue
                is_t = _HAS_TORCH and hasattr(param, "detach") and hasattr(param, "device")
                p_state = self.state.setdefault(param, {})
                if is_t and self.backend != "rust_cpu":
                    if "fused_state" not in p_state:
                        p_state["fused_state"] = torch_init_state(param)
                        p_state["block_shapes"] = _cpu.block_shape_for_ndim(tuple(param.shape))
                    fst, seed = p_state["fused_state"], self.gnco_config.seed
                    if HAS_TRITON and param.is_cuda and self.backend == "triton":
                        try:
                            s_act, esc_due = triton_fused_step(
                                param, grad, loss_val, fst, seed, return_dx=bool(p_state["block_shapes"])
                            )
                        except RuntimeError:
                            s_act, esc_due = torch_fused_step(param, grad, loss_val, fst, seed)
                    else:
                        s_act, esc_due = torch_fused_step(param, grad, loss_val, fst, seed)
                    p_state["escape_poll_due"] = bool(esc_due)
                    if p_state["block_shapes"]:
                        p_state["last_tau_mat"] = apply_2d_spectral_blend_torch(
                            param, s_act, fst, tuple(param.shape), seed
                        )
                    continue
                _cpu.rust_cpu_step(param, grad, p_state, loss_val, self.gnco_config, is_t)
        self.step_count += 1
        _sh.emit_step_hooks(self, loss_val, skipped=False)
        return loss_obj
