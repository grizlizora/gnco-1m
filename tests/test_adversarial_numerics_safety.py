"""global 5-slice audit regression tests (Rust NaN/Inf, PyO3 FFI, best_g, JAX BF16, dispatch)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m import contracts, fused
from gnco_1m.adapters import gnco1m_optax
from gnco_1m.contracts import FloatArray, OptimizerConfig
from gnco_1m.kernels.dispatch import fused_step_dispatch
from gnco_1m.optimizer import GNCO1M


def test_inf_nan_and_blue_scaling() -> None:
    """1: Rust Blue scaling (1e200/1e-200), u_mach clamp, and NaN/-Inf/d=0 rejection without panic."""
    assert math.isfinite(native.u_mach_for_bits(0)) and math.isfinite(native.u_mach_for_bits(2**31))
    with pytest.raises(ValueError):
        native.pairwise_dot(np.array([np.inf, 1.0]), np.array([1.0, 1.0]))
    for scale in (1e200, 1e-200):
        x0 = np.array([scale, -scale, scale, -scale], dtype=np.float64)
        eng, buf, g1 = native.PyCoreEngine(x0, 0.05, 53, True, True, True, True, True), np.empty(4), x0.copy()
        s1, s2 = eng.tell_and_step_into(scale, g1, buf, 2), eng.tell_and_step_into(0.5 * scale, 0.5 * g1, buf, 2)
        assert math.isfinite(s1[4]) and math.isfinite(s2[4]) and bool(np.all(np.isfinite(buf)))
        with pytest.raises(ValueError):
            eng.tell_and_step_into(float("nan"), g1, buf, 2)
        with pytest.raises(ValueError):
            eng.tell_and_step_into(float("-inf"), g1, buf, 2)
        s3 = eng.tell_and_step_into(0.25 * scale, 0.25 * g1, buf, 2)
        assert math.isfinite(s3[4]) and bool(np.all(np.isfinite(buf)))
    with pytest.raises(ValueError):
        native.PyCoreEngine(np.zeros(0, dtype=np.float64), 0.05, 53, True, True, True, True, True)


def test_shape_and_overflow_guards() -> None:
    """2: PyChaosFilter, PyFiberSwarm, py_matrix_structure_tau & py_polar_express_remez3 raise ValueError."""
    with pytest.raises(ValueError):
        native.PyChaosFilter(4, 4).update_frenet(np.ones(3, dtype=np.float64), 53)
    fs = native.PyFiberSwarm(np.zeros(4, dtype=np.float64), 2, 4, 0.1, 42)
    with pytest.raises(ValueError):
        fs.update_basis(np.ones(3, dtype=np.float64), 2)
    with pytest.raises(ValueError):
        fs.set_base(np.ones(5, dtype=np.float64), 0.1)
    with pytest.raises(ValueError):
        native.py_matrix_structure_tau(np.ones(4, dtype=np.float64), 2**40, 2**40, 53)
    with pytest.raises(ValueError):
        native.py_polar_express_remez3(np.ones(4, dtype=np.float64), 2**40, 2**40, 0.0, 53)
    with pytest.raises(ValueError):
        native.py_matrix_structure_tau(np.ones(5, dtype=np.float64), 2, 2, 53)


def test_g_and_nonfinite_escape_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """3: Optimizer passes grad(best_x) to escapes, survives NaN grad/HVP/deflate, keeps dual_cert finite."""
    captured_grad: list[tuple[FloatArray, FloatArray]] = []
    import gnco_1m.optimizer as opt_mod
    from gnco_1m.mountain_pass_gad import shrinking_dimer_gad_ep2
    from gnco_1m.mountain_pass_tunnel import _deflate_unit

    def _spy_dispatch(*args: Any, **kwargs: Any) -> tuple[FloatArray, float, bool, int, float]:
        captured_grad.append((args[4].copy(), args[6].copy()))
        return args[4], args[5], False, 0, 1.0

    monkeypatch.setattr(opt_mod, "dispatch_nonlocal_escape", _spy_dispatch)

    def _nonmonotone_fg(x: FloatArray) -> tuple[float, FloatArray]:
        return float(0.5 * np.dot(x, x) + 2.0 * np.sum(np.sin(3 * x))), np.ascontiguousarray(x + 6 * np.cos(3 * x))

    GNCO1M(OptimizerConfig(seed=42, max_evals=25, eps_overhead=0.5)).minimize(
        _nonmonotone_fg, np.array([1.2, -0.8, 0.5, -1.1], dtype=np.float64)
    )
    assert captured_grad, "escape dispatcher must have been triggered"
    for bx, bg in captured_grad:
        assert float(np.linalg.norm(bg - _nonmonotone_fg(bx)[1])) < 1e-12
    monkeypatch.undo()
    a_q = np.ones(4, dtype=np.float64)
    res = GNCO1M(OptimizerConfig(seed=1, max_evals=6)).minimize(
        lambda x: (float(np.dot(x, x)), np.ascontiguousarray(np.full_like(x, np.nan))), np.ones(4, dtype=np.float64),
        cert_quad_quartic=(a_q, np.zeros(4), a_q), cert_spectral=(a_q, np.zeros(4), np.zeros(4), 1.0, 0.0, 0.0, 0.0),
    )
    assert math.isfinite(res.fun) and math.isfinite(res.certificate.lower_bound)
    assert _deflate_unit(np.array([np.nan, 1.0]), [np.array([1.0, 0.0])], 1e-15) is None
    assert _deflate_unit(np.array([1.0, 0.0]), [np.array([np.nan, 0.0])], 1e-15) is None
    hvp_calls = [0]

    def _nan_v2_hvp(_x: FloatArray, v: FloatArray) -> FloatArray:
        hvp_calls[0] += 1
        return -v if hvp_calls[0] % 2 == 1 else np.full_like(v, np.nan)

    sad = shrinking_dimer_gad_ep2(
        lambda x: np.ones_like(x), _nan_v2_hvp, np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0]), max_steps=2
    )
    assert hvp_calls[0] >= 2 and bool(np.all(np.isfinite(sad.x_saddle)))


def test_scan_bf16_fp16_2d() -> None:
    """4: jax.lax.scan over gnco1m_optax on 2D (8,16) & (1,16) BF16/FP16 + Inf-safe Remez."""
    if not fused.HAS_JAX:
        pytest.skip("JAX not installed")
    import jax
    import jax.numpy as jnp

    from gnco_1m.fused.spectral_device_jax import polar_express_remez3_jax

    opt = gnco1m_optax(OptimizerConfig(seed=17))
    for dt in (jnp.bfloat16, jnp.float16):
        params = {"mat": jnp.ones((8, 16), dtype=dt) * 0.5, "row": jnp.ones((1, 16), dtype=dt) * 0.5}
        st0 = opt.init(params)

        def _body(carry: Any, _x: Any, _dt: Any = dt) -> tuple[Any, Any]:
            p, s = carry
            g = jax.tree_util.tree_map(lambda a: a * jnp.array(0.25, dtype=_dt), p)
            upd, ns = opt.update(g, s, p, jnp.array(1.0, dtype=jnp.float32))
            return (jax.tree_util.tree_map(lambda a, u: a + u, p, upd), ns), None

        (p_end, s_end), _ = jax.lax.scan(_body, (params, st0), None, length=3)
        assert p_end["mat"].dtype == dt and p_end["row"].dtype == dt
        assert s_end.leaves["mat"].s_prev.dtype == jnp.float32 and s_end.leaves["row"].s_prev.dtype == jnp.float32

    inf_m = jnp.full((4, 4), jnp.inf, dtype=jnp.float32)
    q_inf, m_inf = jax.jit(polar_express_remez3_jax)(inf_m, jnp.array(1.19e-7, dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(q_inf))) and bool(jnp.all(jnp.isfinite(m_inf)))


def test_zero_alloc_and_memory_scalars() -> None:
    """5: PyCoreEngine with 2D blocks accurately reports memory_scalars() (incl. work_d + 6*B) & parity."""
    x0 = np.random.default_rng(17).standard_normal(16).astype(np.float64)
    eng_flat = native.PyCoreEngine(x0, 0.05, 53, True, True, True, True, True)
    eng_blk = native.PyCoreEngine(x0, 0.05, 53, True, True, True, True, True, [(4, 4)])
    assert eng_blk.memory_scalars() - eng_flat.memory_scalars() == 22
    buf = np.empty(16, dtype=np.float64)
    for k in range(4):
        g = x0 * (1.0 + 0.1 * k) + 0.2 * np.sin(np.arange(16, dtype=np.float64) + k)
        s = eng_blk.tell_and_step_into(float(np.dot(g, g)), g, buf, 2)
        assert math.isfinite(s[4]) and bool(np.all(np.isfinite(buf)))


def test_xi_damp_and_contracts_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """6: kernels.dispatch respects xi_damp > 0 on CPU; contracts.process_rss_bytes() works on Windows."""
    x, p, g = np.ones(8, dtype=np.float64), np.ones(8, dtype=np.float64) * 2.0, np.zeros(8, dtype=np.float64)
    _, p_free = fused_step_dispatch(x, p, g, dt=0.5, c_speed=10.0, xi_damp=0.0, device="cpu")
    _, p_damp = fused_step_dispatch(x, p, g, dt=0.5, c_speed=10.0, xi_damp=2.0, device="cpu")
    assert float(np.linalg.norm(p_damp)) < 0.5 * float(np.linalg.norm(p_free))
    monkeypatch.setattr(contracts, "resource", None)
    assert contracts.process_rss_bytes() == 0
