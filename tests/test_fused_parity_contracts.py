"""audit closure tests: Case-3 JAX/PyTorch parity, 2D Remez wiring, U4 guards, 2-stage reduce."""

from __future__ import annotations

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m import fused
from gnco_1m.adapters import GNCO1MTorchOptimizer, gnco1m_optax
from gnco_1m.contracts import OptimizerConfig


def _steep_nonmonotone_fg(x: np.ndarray, step_idx: int) -> tuple[float, np.ndarray]:
    """Steep anharmonic potential with a controlled non-monotone energy spike triggering Case-3 rollback."""
    base_f = float(0.5 * np.sum((x - 0.25) ** 2) + 0.4 * np.sum(x**4) + 0.1 * np.sum((x[:-1] - x[1:]) ** 2))
    bump = 25.0 if step_idx in (3, 4) else 0.0
    g = (x - 0.25) + 1.6 * (x**3)
    g[:-1] += 0.2 * (x[:-1] - x[1:])
    g[1:] -= 0.2 * (x[:-1] - x[1:])
    return base_f + bump, np.ascontiguousarray(g, dtype=np.float64)


def test_jax_and_torch_case3_rollback_and_step0_parity() -> None:
    """Check 1: 15-step Case-3 rollback parity (< 1e-8 FP64, < 1e-4 FP32) across Rust, JAX, PyTorch."""
    x0 = np.array([1.2, -1.1, 0.9, -0.8, 1.3, -0.7, 0.6, -1.0], dtype=np.float64)
    eng = native.PyCoreEngine(x0, 0.05, 53, False, True, True, False, True)
    xr, e_rust, saw_rollback = x0.copy(), 0.0, False
    for k in range(15):
        fv, gv = _steep_nonmonotone_fg(xr, k)
        out = eng.tell_and_step(fv, gv)
        xr, e_rust = np.asarray(out[0]), float(out[4])
        saw_rollback = saw_rollback or (not bool(out[5]))
    assert saw_rollback, "test objective must trigger at least one Case-3 rollback"

    if fused.HAS_JAX:
        import jax
        import jax.numpy as jnp
        is_tpu = jax.default_backend() == "tpu"
        if not is_tpu:
            jax.config.update("jax_enable_x64", True)
        dt_j, tol_j = (jnp.float32, 1e-3) if is_tpu else (jnp.float64, 1e-8)
        step_jit, xj = jax.jit(fused.jax_fused_step), jnp.asarray(x0, dtype=dt_j)
        sj = fused.jax_init_state(xj)
        for k in range(15):
            fv, gv = _steep_nonmonotone_fg(np.asarray(xj, dtype=np.float64), k)
            upd, sj = step_jit(xj, jnp.asarray(gv, dtype=dt_j), jnp.asarray(fv, dtype=dt_j), sj)
            xj = xj + upd
        assert float(np.linalg.norm(np.asarray(xj, dtype=np.float64) - xr)) < tol_j
        assert abs(float(sj.last_energy) - e_rust) < tol_j

    if fused.HAS_TORCH:
        import torch

        for dt_t, tol in [(torch.float64, 1e-8), (torch.float32, 1e-4)]:
            pt = torch.tensor(x0, dtype=dt_t, device="cpu")
            st = fused.torch_init_state(pt)
            for k in range(15):
                fv, gv = _steep_nonmonotone_fg(pt.detach().cpu().to(torch.float64).numpy(), k)
                fused.torch_fused_step(pt, torch.tensor(gv, dtype=dt_t), fv, st)
            assert float(np.linalg.norm(pt.detach().cpu().to(torch.float64).numpy() - xr)) < tol
            assert abs(st.last_energy - e_rust) < tol


def test_fused_2d_remez_wiring_jax_and_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check 2: 2D (16, 32) fused Remez activates (tau_mat > 0.3), 0 jaxpr host callbacks, 0 .numpy()."""
    if not (fused.HAS_JAX or fused.HAS_TORCH):
        pytest.skip("requires JAX or PyTorch")
    rng = np.random.default_rng(62)
    u_m, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    v_m, _ = np.linalg.qr(rng.standard_normal((32, 16)))
    aniso = (u_m @ np.diag(np.geomspace(10.0, 0.05, 16)) @ v_m.T).astype(np.float32)

    if fused.HAS_JAX:
        import jax
        import jax.numpy as jnp

        tau_j = float(fused.tau_mat_jax(jnp.asarray(aniso), jnp.array(1e-7, dtype=jnp.float32)))
        assert tau_j > 0.3
        opt = gnco1m_optax(OptimizerConfig(seed=7))
        params, grads = {"w": jnp.asarray(aniso)}, {"w": jnp.asarray(aniso) * 0.2}
        st = opt.init(params)
        upd, st2 = jax.jit(opt.update)(grads, st, params, jnp.array(2.0, dtype=jnp.float32))
        assert upd["w"].shape == (16, 32) and int(st2.step) == 1
        jaxpr_str = str(jax.make_jaxpr(opt.update)(grads, st, params, jnp.array(2.0, dtype=jnp.float32)))
        for forbidden in ("io_callback", "pure_callback", "debug_callback", "host_callback"):
            assert forbidden not in jaxpr_str

    if fused.HAS_TORCH:
        import torch

        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        w = torch.nn.Parameter(torch.tensor(aniso, dtype=torch.float32, device=dev))
        w.grad = torch.tensor(aniso * 0.2, dtype=torch.float32, device=dev)
        opt_t = GNCO1MTorchOptimizer([w], OptimizerConfig(seed=7))

        def _forbid_numpy(*_a: object, **_k: object) -> None:
            raise AssertionError("forbidden .numpy() copy during fused 2D Remez step")

        monkeypatch.setattr(torch.Tensor, "numpy", _forbid_numpy)
        opt_t.step(lambda: 2.0)
        p_st = opt_t.state[w]
        assert p_st["last_tau_mat"] > 0.3 and "escape_poll_due" in p_st
        monkeypatch.undo()


def test_validation_guards_and_overflow_nan_safety() -> None:
    """Check 3: mismatched block_shapes -> ValueError; max_rank=9 -> ValueError; 1e200/NaN safe; BF16 rb."""
    with pytest.raises(ValueError, match="block_shapes"):
        native.PyCoreEngine(np.zeros(10), 0.05, 53, True, True, True, True, True, [(3, 3)])

    big = np.full(16, 1e200, dtype=np.float64)
    tau_big = native.py_matrix_structure_tau(big, 4, 4, 53)
    q_big, m_big, _ = native.py_polar_express_remez3(big, 4, 4, 0.0, 53)
    assert np.isfinite(tau_big) and np.all(np.isfinite(q_big)) and np.all(np.isfinite(m_big))
    nan_arr = np.array([np.nan] + [1.0] * 15, dtype=np.float64)
    with pytest.raises(ValueError, match="non-finite"):
        native.py_matrix_structure_tau(nan_arr, 4, 4, 53)

    if fused.HAS_JAX:
        import jax.numpy as jnp
        with pytest.raises(ValueError, match="max_rank"):
            fused.jax_init_state(jnp.zeros(8), max_rank=9)
    if fused.HAS_TORCH:
        import torch
        with pytest.raises(ValueError, match="max_rank"):
            fused.torch_init_state(torch.zeros(8), max_rank=9)
        w_bf = torch.full((32,), 1.0, dtype=torch.bfloat16)
        st_bf = fused.torch_init_state(w_bf)
        fused.torch_fused_step(w_bf, torch.full((32,), 0.5, dtype=torch.bfloat16), 1.0, st_bf)
        x_base = w_bf.to(torch.float32) - st_bf.s_prev
        fused.torch_fused_step(w_bf, torch.full((32,), 0.5, dtype=torch.bfloat16), 1e4, st_bf)
        assert float(torch.max(torch.abs(st_bf.s_prev - (w_bf.to(torch.float32) - x_base)))) < 1e-6


def test_two_stage_chunked_reduction_arbitrary_d() -> None:
    """Check 4: _two_stage_reduce_ref with n_blocks=5000 > 4096 matches exact FP64 dots < 1e-12."""
    rng = np.random.default_rng(64)
    d = 5000 * 64  # n_blocks = 5000 > 4096 across 5 chunks of block_r=1024
    x, g, gp = rng.standard_normal(d), rng.standard_normal(d), rng.standard_normal(d)
    s, p = rng.standard_normal(d), rng.standard_normal(d)
    got = fused._two_stage_reduce_ref(x, g, gp, s, p, block_size=64, block_r=1024)
    y = g - gp
    expected = np.array([
        np.dot(x, x), np.dot(g, g), np.dot(gp, gp), np.dot(s, s), np.dot(y, y),
        np.dot(s, y), np.dot(g, gp), np.dot(p, p), np.dot(p, g), np.dot(s, gp),
    ], dtype=np.float64)
    assert got.shape == (10,)
    rel_err = np.max(np.abs(got - expected) / np.maximum(np.abs(expected), 1.0))
    assert float(rel_err) < 1e-12
