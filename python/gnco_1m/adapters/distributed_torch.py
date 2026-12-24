"""DDP / FSDP2 (DTensor) ZeRO-1 sharded GNCO1MDistributedOptimizer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from gnco_1m.adapters import distributed_helpers as dh
from gnco_1m.adapters.step_hooks import PostStepHook, PreStepHook, TelemetrySink, emit_step_hooks, run_pre_step_hook
from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer
from gnco_1m.adapters.torch_adapter_cpu import collect_dist_diagnostics, owner_single_step
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused.state_quant import state_nbytes
from gnco_1m.fused.stochastic_torch_batch import stochastic_torch_group_step
from gnco_1m.fused.torch_step_math import torch

__all__ = ["GNCO1MDistributedOptimizer"]


class GNCO1MDistributedOptimizer(GNCO1MTorchOptimizer):
    """Multi-rank ZeRO-1 / DDP / FSDP2 distributed optimizer with LPT ownership & pipelined broadcast."""

    def __init__(
        self, params: Iterable[Any], config: OptimizerConfig | None = None, backend: str = "auto",
        lr: float | None = None, weight_decay: float = 0.0, stochastic: bool = False,
        state_quant: str = "fp32", process_group: Any = None, grad_sync: str = "none",
        strict_finite_consensus: bool = True, dtensor_2d_mode: str = "auto",
        pre_step_hook: PreStepHook | None = None, post_step_hook: PostStepHook | None = None,
        telemetry_sink: TelemetrySink | None = None,
    ) -> None:
        if grad_sync not in ("none", "reduce_owner"):
            raise ValueError(f"unsupported grad_sync: {grad_sync!r}")
        if dtensor_2d_mode not in ("auto", "dist_gram", "gather_owner", "local_fallback"):
            raise ValueError(f"unsupported dtensor_2d_mode: {dtensor_2d_mode!r}")
        super().__init__(
            params, config=config, backend=backend, lr=lr, weight_decay=weight_decay,
            stochastic=stochastic, state_quant=state_quant, pre_step_hook=pre_step_hook,
            post_step_hook=post_step_hook, telemetry_sink=telemetry_sink,
        )
        self.process_group, self.grad_sync = process_group, grad_sync
        self.strict_finite_consensus, self.dtensor_2d_mode = bool(strict_finite_consensus), dtensor_2d_mode

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        is_init, rank, world_size = dh.get_dist_info(self.process_group)
        if not is_init or world_size <= 1:
            return super().step(closure)
        assert torch is not None
        import torch.distributed as dist

        loss_obj = closure() if closure is not None else None
        loss_val = float(loss_obj.item() if hasattr(loss_obj, "item") else loss_obj) if loss_obj is not None else 0.0
        entries = [
            (p, float(g.get("lr", self.lr)) * float(g.get("lr_scale", 1.0)),
             float(g.get("weight_decay", self.weight_decay)))
            for g in self.param_groups for p in g["params"] if getattr(p, "requires_grad", True)
        ]
        all_params = [e[0] for e in entries]
        local_ok = run_pre_step_hook(self, loss_val)
        if not all_params:
            if not local_ok:
                self.skipped_steps += 1
            emit_step_hooks(self, loss_val, skipped=not local_ok)
            return loss_obj
        dev = getattr(all_params[0], "_local_tensor", all_params[0]).device
        approved = (
            dh.all_grads_finite_consensus(all_params, self.process_group, dev, local_ok=local_ok)
            if self.strict_finite_consensus else (
                dh.all_grads_finite_consensus([], self.process_group, dev, local_ok=local_ok)
                if self.pre_step_hook is not None else True
            )
        )
        if not approved:
            self.skipped_steps += 1
            emit_step_hooks(self, loss_val, skipped=True)
            return loss_obj
        owners = dh.assign_param_owners(all_params, world_size)
        regular_active: list[tuple[Any, int, Any, float, float]] = []
        owned_buckets: dict[tuple[float, float], list[Any]] = defaultdict(list)
        for (p, p_lr, p_wd), owner in zip(entries, owners, strict=True):
            grad = getattr(p, "grad", None)
            if grad is None:
                continue
            if dh.is_dtensor(p):
                dh.dtensor_stochastic_step(
                    p, grad, self.state.setdefault(p, {}), owner, rank, self.process_group, p_lr, p_wd,
                    mode=self.dtensor_2d_mode, state_quant=self.state_quant,
                    seed=self.gnco_config.seed, strict_finite=self.strict_finite_consensus,
                )
                continue
            if self.grad_sync == "reduce_owner":
                g_buf, dst_g = grad.detach().clone(), dh.global_rank(self.process_group, owner)
                dist.reduce(g_buf, dst=dst_g, op=dist.ReduceOp.SUM, group=self.process_group)
                g_use = (g_buf / float(world_size)) if rank == owner else None
            else:
                g_use = grad if rank == owner else None
            regular_active.append((p, owner, g_use, p_lr, p_wd))
            if (
                rank == owner and g_use is not None and self.grad_sync == "none"
                and (self.strict_finite_consensus or bool(torch.isfinite(g_use).all()))
            ):
                owned_buckets[(p_lr, p_wd)].append(p)
        use_group = (
            self.stochastic and self.state_quant == "fp32" and self.backend != "rust_cpu" and self.grad_sync == "none"
        )
        if use_group:
            for (b_lr, b_wd), b_ps in owned_buckets.items():
                stochastic_torch_group_step(b_ps, self.state, lr=b_lr, weight_decay=b_wd)
        pending: list[Any] = []
        for p, owner, g_use, p_lr, p_wd in regular_active:
            if (
                rank == owner and g_use is not None and not use_group
                and (self.strict_finite_consensus or bool(torch.isfinite(g_use).all()))
            ):
                owner_single_step(
                    p, g_use, self.state.setdefault(p, {}), self.stochastic,
                    self.state_quant, p_lr, p_wd, loss_val, self.gnco_config.seed,
                )
            src_g = dh.global_rank(self.process_group, owner)
            pending.append(dist.broadcast(p.data, src=src_g, group=self.process_group, async_op=True))
        for work in pending:
            work.wait()
        self.step_count += 1
        emit_step_hooks(self, loss_val, skipped=False)
        return loss_obj

    def local_state_bytes(self) -> int:
        return state_nbytes(self.state)

    def collect_diagnostics(self) -> dict[str, float]:
        return collect_dist_diagnostics(
            self.param_groups, self.local_state_bytes(), self.process_group,
            dh.get_dist_info(self.process_group), dh.assign_param_owners,
        )
