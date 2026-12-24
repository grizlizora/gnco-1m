"""Zero-dependency duck-typed ecosystem interop: param policies, anchor locks & nullspace hooks."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Protocol, runtime_checkable

from gnco_1m.fused.torch_step_math import torch

__all__ = ["HasGncoParamPolicy", "gnco_param_groups", "register_nullspace_post_hook", "verify_immutable_anchors"]

_FAST_PARAM_NAMES = frozenset({"fast_a", "fast_b", "fast_bias", "out_fa", "out_fb", "out_fbias"})
_IMMUTABLE_BASE_NAMES = frozenset({"base_weight", "base_bias"})
_PHASE2_SHEAF_NAMES = frozenset({"scale", "transition.scale", "out_proj.bias"})


@runtime_checkable
class HasGncoParamPolicy(Protocol):
    """Optional module protocol returning per-parameter policy dicts (frozen, weight_decay, lr_scale)."""
    def gnco_param_policy(self) -> dict[str, dict[str, Any]]: ...


def _unwrap_modules(target: Any) -> list[Any]:
    if hasattr(target, "model") and hasattr(target, "sheaf"):
        return [m for m in (target.model, target.sheaf) if m is not None]
    return [target] if callable(getattr(target, "named_modules", None)) else [m for m in target if m is not None]


def _merge_policy(obj: Any, pmap: dict[str, Any], out: dict[int, dict[str, Any]]) -> None:
    if isinstance(obj, HasGncoParamPolicy) and isinstance(raw := obj.gnco_param_policy(), dict):
        for key, cfg in raw.items():
            if key in pmap and isinstance(cfg, dict):
                out[id(pmap[key])] = cfg


def _collect_metadata(target: Any, roots: list[Any]
                      ) -> tuple[bool, set[int], set[int], set[int], dict[int, dict[str, Any]]]:
    gate_active, immutable_ids, fast_ids = False, set(), set()
    phase2_ids: set[int] = set()
    policy_by_id: dict[int, dict[str, Any]] = {}
    for root in roots:
        for _mod_name, mod in root.named_modules():
            if (gate := getattr(mod, "regime_gate", None)) is not None:
                active = getattr(gate, "active", False)
                if bool(active.item()) if hasattr(active, "item") else bool(active):
                    gate_active = True
            has_verify = callable(getattr(mod, "verify_base_integrity", None))
            for pname, p in mod.named_parameters(recurse=False):
                if has_verify and pname in _IMMUTABLE_BASE_NAMES:
                    immutable_ids.add(id(p))
                if pname in _FAST_PARAM_NAMES:
                    fast_ids.add(id(p))
            if callable(getattr(getattr(mod, "transition", None), "verify_base_integrity", None)):
                phase2_ids.update(id(p) for n, p in mod.named_parameters() if n in _PHASE2_SHEAF_NAMES)
            if isinstance(mod, HasGncoParamPolicy):
                mod_any: Any = mod
                _merge_policy(mod, dict(mod_any.named_parameters()), policy_by_id)
    if isinstance(target, HasGncoParamPolicy) and all(target is not r for r in roots):
        t_map: dict[str, Any] = {k: p for r in reversed(roots) for k, p in r.named_parameters()}
        for pfx, sub in (("model", getattr(target, "model", None)), ("sheaf", getattr(target, "sheaf", None))):
            if sub is not None and callable(getattr(sub, "named_parameters", None)):
                t_map.update({f"{pfx}.{k}": p for k, p in sub.named_parameters()})
        _merge_policy(target, t_map, policy_by_id)
    return gate_active, immutable_ids, fast_ids, phase2_ids, policy_by_id


def gnco_param_groups(
    target: Any, *, lr: float | None = None, weight_decay: float = 0.0,
    fast_lr_scale: float = 1.0, respect_active_gate: bool = True, freeze_phase2: bool = False,
) -> list[dict[str, Any]]:
    """Builds duck-typed optimizer param groups with anchor lock, active-gate freeze & 2D/1D decay."""
    roots = _unwrap_modules(target)
    gate_active, immutable_ids, fast_ids, phase2_ids, policy_by_id = _collect_metadata(target, roots)
    seen: set[int] = set()
    buckets: OrderedDict[tuple[float, float], list[Any]] = OrderedDict()
    for root in roots:
        for full_name, p in root.named_parameters():
            pid = id(p)
            if pid in seen or pid in immutable_ids or not getattr(p, "requires_grad", True):
                continue
            seen.add(pid)
            pol = policy_by_id.get(pid, {})
            if pol.get("frozen") is True or (freeze_phase2 and (pid in fast_ids or pid in phase2_ids)):
                continue
            if respect_active_gate and gate_active and pid not in fast_ids and pol.get("frozen") is not False:
                continue
            no_decay = (getattr(p, "ndim", 1) < 2) or full_name.endswith("bias") or any(
                t in full_name.lower() for t in ("norm", "scale", "gate"))
            p_wd = float(pol["weight_decay"]) if "weight_decay" in pol else (0.0 if no_decay else float(weight_decay))
            lr_sc = float(pol["lr_scale"]) if "lr_scale" in pol else (float(fast_lr_scale) if pid in fast_ids else 1.0)
            buckets.setdefault((p_wd, lr_sc), []).append(p)
    groups: list[dict[str, Any]] = []
    for (p_wd, lr_sc), plist in buckets.items():
        grp: dict[str, Any] = {"params": plist, "weight_decay": p_wd}
        if lr is not None:
            grp["lr"] = float(lr) * lr_sc
        elif lr_sc != 1.0:
            grp["lr_scale"] = lr_sc
        groups.append(grp)
    return groups


def register_nullspace_post_hook(optimizer: Any, param: Any, basis: Any) -> Any:
    """Projects per-step updates of param onto the right nullspace of basis in FP32."""
    if torch is None:
        raise RuntimeError("PyTorch is not installed")
    b = basis.detach().to(device=param.device, dtype=torch.float32)
    b = b.unsqueeze(0) if b.ndim == 1 else b
    _, sv, vh = torch.linalg.svd(b, full_matrices=False)
    tol = float(torch.finfo(torch.float32).eps) * max(b.shape) * (float(sv.max().item()) if sv.numel() else 0.0)
    q_basis = vh[sv > tol].contiguous()
    snap = [param.detach().clone()]

    def _post_hook(_opt: Any, _args: Any, _kwargs: Any) -> None:
        with torch.no_grad():
            if q_basis.numel() > 0:
                p0 = snap[0].to(torch.float32)
                d = param.detach().to(torch.float32) - p0
                param.copy_((p0 + d - (d @ q_basis.T) @ q_basis).to(param.dtype))
            snap[0] = param.detach().clone()

    reg = getattr(optimizer, "register_step_post_hook", None)
    if not callable(reg):
        raise TypeError(f"{type(optimizer).__name__} does not support register_step_post_hook")
    return reg(_post_hook)


def verify_immutable_anchors(target: Any) -> bool:
    """Opt-in diagnostic verifying integrity on all duck-typed submodules exposing verify_base_integrity."""
    for root in _unwrap_modules(target):
        for _name, mod in root.named_modules():
            if callable(fn := getattr(mod, "verify_base_integrity", None)) and not bool(fn()):
                return False
    return True
