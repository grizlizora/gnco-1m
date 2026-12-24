"""mandatory verification tests: relativistic transport, 2D Remez-3, JAX/MPS parity & BF16 SR."""

from __future__ import annotations

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m import fused
from gnco_1m.adapters import GNCO1MTorchOptimizer, gnco1m_optax
from gnco_1m.contracts import OptimizerConfig


def _coupled_nonconvex_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
    f = float(0.5 * np.sum((x - 0.3) ** 2) + 0.15 * np.sum((x[:-1] - x[1:]) ** 2) + 0.05 * np.sum(x**4))
    g = (x - 0.3) + 0.2 * (x**3)
    g[:-1] += 0.3 * (x[:-1] - x[1:])
    g[1:] -= 0.3 * (x[:-1] - x[1:])
    return f, np.ascontiguousarray(g, dtype=np.float64)


def test_exact_relativistic_energy_conservation_1d_and_2d() -> None:
    """Check 1: relativistic_scale_factor preserves K(kappa*p; B_new) == K(p; B_old) < 1e-13 at 5*c."""
    rng = np.random.default_rng(51)
    p, c_speed = rng.standard_normal(16) * 5.0, 1.0
    bp_old = np.diag(np.geomspace(0.5, 4.0, 16)) @ p
    q_old, v_old = float(p @ bp_old), float(bp_old @ bp_old)
    assert np.sqrt(v_old) > 4.0 * c_speed
    k_old = q_old / (np.sqrt(1.0 + v_old / (c_speed**2)) + 1.0)
    _, m_flat, _ = native.py_polar_express_remez3(rng.standard_normal((4, 4)).ravel(), 4, 4, 0.0, 53)
    b_new = np.kron(np.eye(4), np.asarray(m_flat).reshape(4, 4))
    bp_new = b_new @ p
    kappa = native.py_relativistic_scale_factor(k_old, float(p @ bp_new), float(bp_new @ bp_new), c_speed)
    p_tr = kappa * p
    bp_tr = b_new @ p_tr
    k_tr = float(p_tr @ bp_tr) / (np.sqrt(1.0 + float(bp_tr @ bp_tr) / (c_speed**2)) + 1.0)
    assert abs(k_tr - k_old) / k_old < 1e-13


def test_matrix_structure_tau_and_polar_express_remez3_spd() -> None:
    """Check 2: tau_mat == 0 on 1D/rank-1/diag/orthogonal; > 0.3 on dense anisotropic; M_tb SPD."""
    rng = np.random.default_rng(52)
    assert native.py_matrix_structure_tau(rng.standard_normal(8), 1, 8, 53) == 0.0
    r1 = np.outer(rng.standard_normal(6), rng.standard_normal(8)).ravel()
    assert native.py_matrix_structure_tau(r1, 6, 8, 53) < 1e-7
    assert native.py_matrix_structure_tau(np.diag([1.0, 2.0, 5.0, 10.0, 20.0, 50.0]).ravel(), 6, 6, 53) == 0.0
    q_orth, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    assert native.py_matrix_structure_tau(q_orth.ravel(), 6, 6, 53) < 1e-7
    u_m, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    v_m, _ = np.linalg.qr(rng.standard_normal((8, 6)))
    aniso = u_m @ np.diag([10.0, 4.0, 1.5, 0.5, 0.2, 0.05]) @ v_m.T
    assert native.py_matrix_structure_tau(aniso.ravel(), 6, 8, 53) > 0.3
    q_flat, m_flat, iters = native.py_polar_express_remez3(aniso.ravel(), 6, 8, 0.0, 53)
    m_op, q_op = np.asarray(m_flat).reshape(6, 6), np.asarray(q_flat).reshape(6, 8)
    assert iters >= 1 and float(np.min(np.linalg.eigvalsh(m_op))) > 0.0
    assert float(np.linalg.norm(q_op - m_op @ aniso)) < 1e-12
    eng = native.PyCoreEngine(aniso.ravel(), 0.05, 53, True, True, True, True, True, [(6, 8)])
    assert float(np.linalg.norm(eng.spectral_sam_perturbation(np.ones(48), 0.1, 2.0, 0.0))) == 0.0


def test_cross_backend_numerical_parity_rust_jax_torch_mps() -> None:
    """Check 3: 10-step trajectory & energy parity across Rust FP64, jax.jit, PyTorch CPU/MPS."""
    x0 = np.array([1.4, -0.9, 0.7, -1.2, 0.5, -0.6, 1.1, -0.4], dtype=np.float64)
    cg_st = fused.CompactGramState.zeros(8)
    assert fused.push_compact_gram(cg_st, np.ones(8) * 0.1, np.linspace(0.5, 2.0, 8))
    _, q_cg, v_cg = fused.apply_compact_b(cg_st, np.ones(8))
    assert q_cg > 0.0 and v_cg >= (q_cg**2) / 8.0 - 1e-12

    eng = native.PyCoreEngine(x0, 0.05, 53, False, True, False, False, True)
    xr, e_rust = x0.copy(), 0.0
    for _ in range(10):
        fv, gv = _coupled_nonconvex_fg(xr)
        out = eng.tell_and_step(fv, gv)
        xr, e_rust = np.asarray(out[0]), float(out[4])

    if fused.HAS_JAX:
        import jax
        import jax.numpy as jnp
        is_tpu = jax.default_backend() == "tpu"
        if not is_tpu:
            jax.config.update("jax_enable_x64", True)
        dt_j, tol_j = (jnp.float32, 1e-4) if is_tpu else (jnp.float64, 1e-9)
        step_jit = jax.jit(fused.jax_fused_step)
        xj, sj = jnp.asarray(x0, dtype=dt_j), fused.jax_init_state(jnp.asarray(x0, dtype=dt_j))
        for _ in range(10):
            fv, gv = _coupled_nonconvex_fg(np.asarray(xj, dtype=np.float64))
            upd, sj = step_jit(xj, jnp.asarray(gv, dtype=dt_j), jnp.asarray(fv, dtype=dt_j), sj)
            xj = xj + upd
        assert float(np.linalg.norm(np.asarray(xj, dtype=np.float64) - xr)) < tol_j
        assert abs(float(sj.last_energy) - e_rust) < tol_j
    if fused.HAS_TORCH:
        import torch
        cases = [(torch.float64, "cpu", 1e-9), (torch.float32, "cpu", 1e-4)]
        if torch.backends.mps.is_available():
            cases.append((torch.float32, "mps", 1e-4))
        for dt_t, dev_s, tol in cases:
            pt = torch.tensor(x0, dtype=dt_t, device=dev_s)
            st = fused.torch_init_state(pt)
            for _ in range(10):
                fv, gv = _coupled_nonconvex_fg(pt.detach().cpu().to(torch.float64).numpy())
                fused.torch_fused_step(pt, torch.tensor(gv, dtype=dt_t, device=dev_s), fv, st)
            assert float(np.linalg.norm(pt.detach().cpu().to(torch.float64).numpy() - xr)) < tol
            assert abs(st.last_energy - e_rust) < tol


def test_and_5_zero_host_sync_jaxpr_zero_cpu_copy_torch_and_bf16_sr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks 4 & 5: zero host callback in jaxpr; zero .numpy()/CPU copy in PyTorch; BF16 Philox SR."""
    assert isinstance(fused.HAS_TRITON, bool)
    if fused.HAS_JAX:
        import jax
        import jax.numpy as jnp

        opt = gnco1m_optax(OptimizerConfig(seed=7))
        params, grads = {"w": jnp.ones((4, 4), dtype=jnp.float32)}, {"w": jnp.full((4, 4), 0.25, dtype=jnp.float32)}
        st = opt.init(params)
        upd, st2 = jax.jit(opt.update)(grads, st, params, jnp.array(1.0, dtype=jnp.float32))
        assert upd["w"].shape == (4, 4) and int(st2.step) == 1
        jaxpr_str = str(jax.make_jaxpr(opt.update)(grads, st, params, jnp.array(1.0, dtype=jnp.float32)))
        for forbidden in ("io_callback", "pure_callback", "debug_callback", "host_callback"):
            assert forbidden not in jaxpr_str

    if fused.HAS_TORCH:
        import torch

        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        w = torch.nn.Parameter(torch.randn((4, 4), dtype=torch.float32, device=dev))
        w.grad = torch.ones_like(w) * 0.2
        opt_t = GNCO1MTorchOptimizer([w], OptimizerConfig(seed=7))

        def _forbid_numpy(*_a: object, **_k: object) -> None:
            raise AssertionError("forbidden .numpy() host copy during PyTorch fused step")

        monkeypatch.setattr(torch.Tensor, "numpy", _forbid_numpy)
        opt_t.step(lambda: 1.5)
        assert "fused_state" in opt_t.state[w] and w.device.type == dev
        monkeypatch.undo()

        x_bf = torch.full((4096,), 1.0, dtype=torch.bfloat16, device=dev)
        tiny_step = torch.full((4096,), 0.2 * (2.0**-7), dtype=torch.float32, device=dev)
        x_new, s_act = fused.philox_bf16_sr_add(x_bf, tiny_step, step_id=3, seed=42)
        assert float(torch.max(torch.abs(s_act - (x_new.to(torch.float32) - x_bf.to(torch.float32))))) == 0.0
        assert float(torch.mean(s_act)) > 0.0
