"""Pure functional JAX / Optax adapter routing through zero-host-sync fused 2-pass XLA kernel."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import FloatArray, OptimizerConfig
from gnco_1m.fused.jax_kernel import HAS_JAX, FusedJaxState, jax_fused_step, jax_init_state
from gnco_1m.fused.jax_step_math import jnp as jax_np
from gnco_1m.fused.spectral_device import apply_2d_spectral_blend_jax

if HAS_JAX:
    import jax


class JaxOptaxState(NamedTuple):
    """Pure JAX PyTree state for jax.jit(opt.update) with zero host callbacks."""
    leaves: Any
    step: Any

@dataclass(frozen=True)
class LeafState:
    """Immutable per-leaf NumPy state for non-JAX functional Optax callers."""
    p: FloatArray
    x_sf_avg: FloatArray
    g_prev: FloatArray
    s_prev: FloatArray
    f_prev: float
    eta: float
    step: int

@dataclass(frozen=True)
class OptaxState:
    """Pure immutable NumPy Optax state tree."""
    leaves: tuple[tuple[str, LeafState], ...]
    step: int = 0

@dataclass(frozen=True)
class GradientTransformation:
    """Optax-compatible (init, update) transformation pair."""
    init: Callable[[Any], Any]
    update: Callable[[Any, Any, Any, Any], tuple[Any, Any]]


def _is_jax_tree(tree: Any) -> bool:
    if not HAS_JAX:
        return False
    leaves = jax.tree_util.tree_leaves(tree)
    return bool(leaves) and any(isinstance(x, (jax.Array, jax.core.Tracer)) for x in leaves)


def _flatten_np(tree: Any, prefix: str = "r") -> list[tuple[str, FloatArray, tuple[int, ...]]]:
    if isinstance(tree, dict):
        return [it for k in sorted(tree) for it in _flatten_np(tree[k], f"{prefix}.{k}")]
    if isinstance(tree, (list, tuple)):
        return [it for i, v in enumerate(tree) for it in _flatten_np(v, f"{prefix}[{i}]")]
    arr = np.ascontiguousarray(np.asarray(tree, dtype=np.float64))
    return [(prefix, arr.ravel(), arr.shape)]


def _rebuild_np(template: Any, flat_u: dict[str, np.ndarray], prefix: str = "r") -> Any:
    if isinstance(template, dict):
        return {k: _rebuild_np(template[k], flat_u, f"{prefix}.{k}") for k in template}
    if isinstance(template, list):
        return [_rebuild_np(v, flat_u, f"{prefix}[{i}]") for i, v in enumerate(template)]
    if isinstance(template, tuple):
        return tuple(_rebuild_np(v, flat_u, f"{prefix}[{i}]") for i, v in enumerate(template))
    return flat_u[prefix]


def gnco1m_optax(config: OptimizerConfig | None = None) -> GradientTransformation:
    """Optax transformation: pure-device jax.jit 2-pass XLA for JAX trees, Rust FP64 for NumPy."""
    cfg = config or OptimizerConfig()
    u = native.u_mach_for_bits(cfg.mantissa_bits)

    def init_fn(params: Any) -> Any:
        if _is_jax_tree(params):
            import jax.numpy as jnp
            return JaxOptaxState(jax.tree_util.tree_map(jax_init_state, params), jnp.array(0, dtype=jnp.int32))
        leaves = [
            (k, LeafState(np.zeros_like(v), v.copy(), np.zeros_like(v), np.zeros_like(v), float("inf"), 0.0, 0))
            for k, v, _ in _flatten_np(params)
        ]
        return OptaxState(leaves=tuple(leaves), step=0)

    def update_fn(grads: Any, state: Any, params: Any, loss: Any = 0.0) -> tuple[Any, Any]:
        if isinstance(state, JaxOptaxState):
            assert HAS_JAX
            g_leaves, treedef = jax.tree_util.tree_flatten(grads)
            p_leaves = jax.tree_util.tree_leaves(params)
            s_leaves = jax.tree_util.tree_leaves(state.leaves, is_leaf=lambda x: isinstance(x, FusedJaxState))
            upd_l, next_s = [], []
            for gv, pv, sv in zip(g_leaves, p_leaves, s_leaves, strict=True):
                step_flat, n_sv = jax_fused_step(pv.ravel(), gv.ravel(), loss, sv)
                if pv.ndim >= 2:
                    work_dt = n_sv.p.dtype
                    step_w = step_flat.astype(work_dt)
                    u_j = jax_np.array(float(jax_np.finfo(work_dt).eps), dtype=work_dt)
                    p_ref = jax_np.where(jax_np.dot(n_sv.p, n_sv.p) > u_j, n_sv.p, gv.ravel().astype(work_dt))
                    x_n = jax_np.linalg.norm(pv.ravel().astype(work_dt) + step_w)
                    eta_u = jax_np.where(n_sv.count == 0, n_sv.eta, n_sv.alpha_pre)
                    step_w = apply_2d_spectral_blend_jax(step_w, p_ref, tuple(pv.shape), n_sv.gamma_0, x_n, eta_u, u_j)
                    n_sv = n_sv._replace(s_prev=step_w.astype(work_dt))
                    step_flat = step_w.astype(pv.dtype)
                upd_l.append(step_flat.reshape(pv.shape))
                next_s.append(n_sv)
            ns_tree = jax.tree_util.tree_unflatten(treedef, next_s)
            return jax.tree_util.tree_unflatten(treedef, upd_l), JaxOptaxState(ns_tree, state.step + 1)
        leaf_map, flat_p = dict(state.leaves), {k: (v, sh) for k, v, sh in _flatten_np(params)}
        updates_map: dict[str, np.ndarray] = {}
        nl: list[tuple[str, LeafState]] = []
        for key, gv, shape in _flatten_np(grads):
            pv, ls = flat_p[key][0], leaf_map[key]
            g_n = float(np.sqrt(native.pairwise_dot(gv, gv)))
            x_n = float(np.sqrt(native.pairwise_dot(pv, pv)))
            eta = min(1.0, 0.5 * max(x_n, 1.0) / max(g_n, u)) if ls.step == 0 else ls.eta
            if ls.step > 0:
                yv = np.ascontiguousarray(gv - ls.g_prev, dtype=np.float64)
                sy, s2 = float(native.pairwise_dot(ls.s_prev, yv)), float(native.pairwise_dot(ls.s_prev, ls.s_prev))
                if abs(sy) > u * max(s2, u):
                    eta = 0.5 * eta + 0.5 * float(np.clip(s2 / abs(sy), 0.25 * eta, 2.0 * eta))
            sv, p_new, _, _ = native.PyEnergyLedger(0.0, float(loss)).conformal_step(
                ls.p.copy(), gv, min(1.0, float(np.sqrt(eta))), max(max(x_n, 1.0) / max(eta, u), 1.0), 0.0
            )
            updates_map[key] = sv.reshape(shape)
            xa = ls.x_sf_avg + (pv + sv - ls.x_sf_avg) / float(ls.step + 2)
            nl.append((key, LeafState(p_new, xa, gv.copy(), sv.copy(), float(loss), eta, ls.step + 1)))
        return _rebuild_np(grads, updates_map), OptaxState(leaves=tuple(nl), step=state.step + 1)

    return GradientTransformation(init=init_fn, update=update_fn)
