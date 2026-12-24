"""parity closure tests: JAX vs PyTorch 2D Remez parity, compact_gram guard, Triton control."""

from __future__ import annotations

import numpy as np
import pytest

from gnco_1m import fused
from gnco_1m.adapters import gnco1m_optax
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused.triton_ref import _two_stage_reduce_ref, triton_scalar_control


def test_jax_vs_torch_2d_remez_parity_and_s_prev_sync() -> None:
    """Check 1: JAX vs PyTorch 2D Remez parity (< 1e-6 FP64) + n_sv.s_prev == blended 2D step."""
    if not (fused.HAS_JAX and fused.HAS_TORCH):
        pytest.skip("requires both JAX and PyTorch")
    import jax
    import jax.numpy as jnp
    import torch

    is_tpu = jax.default_backend() == "tpu"
    if not is_tpu:
        jax.config.update("jax_enable_x64", True)
    dt_t, dt_j, tol_j = (torch.float32, jnp.float32, 1e-3) if is_tpu else (torch.float64, jnp.float64, 1e-6)
    rng = np.random.default_rng(71)
    u_m, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    v_m, _ = np.linalg.qr(rng.standard_normal((32, 16)))
    w_np = u_m @ np.diag(np.geomspace(10.0, 0.05, 16)) @ v_m.T
    g_np = w_np * 0.25

    w_t = torch.nn.Parameter(torch.tensor(w_np, dtype=dt_t))
    g_t = torch.tensor(g_np, dtype=dt_t)
    st_t = fused.torch_init_state(w_t)
    s_act, _ = fused.torch_fused_step(w_t, g_t, 2.0, st_t)
    tau_t = fused.apply_2d_spectral_blend_torch(w_t, s_act, st_t, (16, 32))
    assert tau_t > 0.3

    opt = gnco1m_optax(OptimizerConfig(seed=7))
    params, grads = {"w": jnp.asarray(w_np, dtype=dt_j)}, {"w": jnp.asarray(g_np, dtype=dt_j)}
    st_j = opt.init(params)
    upd_j, st_j2 = jax.jit(opt.update)(grads, st_j, params, jnp.array(2.0, dtype=dt_j))
    step_j = np.asarray(upd_j["w"], dtype=np.float64).ravel()
    step_t = st_t.s_prev.detach().cpu().numpy().astype(np.float64)
    assert float(np.linalg.norm(step_j - step_t)) < tol_j
    sp_err = float(np.linalg.norm(np.asarray(st_j2.leaves["w"].s_prev, dtype=np.float64) - step_j))
    assert sp_err < (1e-5 if is_tpu else 1e-12)


def test_compact_gram_max_rank_guard() -> None:
    """Check 2: CompactGramState.zeros rejects out-of-range max_rank instead of silently clamping."""
    with pytest.raises(ValueError, match="max_rank"):
        fused.CompactGramState.zeros(4, max_rank=9)
    with pytest.raises(ValueError, match="max_rank"):
        fused.CompactGramState.zeros(4, max_rank=0)


def test_triton_scalar_control_case1_and_case3_parity() -> None:
    """Check 3: triton_scalar_control Case-1 zh_q/last_energy & Case-3 rollback parity (< 1e-10)."""
    if not fused.HAS_TORCH:
        pytest.skip("requires PyTorch")
    import torch

    rng = np.random.default_rng(73)
    x0, g0 = rng.standard_normal(16), rng.standard_normal(16)
    p_ref = torch.tensor(x0, dtype=torch.float64)
    st_ref = fused.torch_init_state(p_ref)
    st_tri = fused.torch_init_state(torch.tensor(x0, dtype=torch.float64))
    u = float(torch.finfo(torch.float64).eps)

    # Step 0 (Case 1)
    s0 = _two_stage_reduce_ref(x0, g0, np.zeros(16), np.zeros(16), np.zeros(16), block_size=16)
    cp0, cg0, sc0, pd0, rb0 = triton_scalar_control([float(v) for v in s0], 2.0, st_tri, 16, u)
    s_act0, _ = fused.torch_fused_step(p_ref, torch.tensor(g0, dtype=torch.float64), 2.0, st_ref)
    assert rb0 == 0 and abs(st_tri.last_energy - st_ref.last_energy) < 1e-10
    assert abs(st_tri.zh_q - st_ref.zh_q) < 1e-10
    step_tri0 = sc0 * (st_tri.gamma_0 * (cp0 * np.zeros(16) + cg0 * g0))
    assert float(np.linalg.norm(step_tri0 - s_act0.numpy())) < 1e-10

    # Sync state before triggering Case-3 energy spike at step 1
    st_tri.p.copy_(st_ref.p)
    st_tri.s_prev.copy_(st_ref.s_prev)
    st_tri.g_prev.copy_(st_ref.g_prev)
    st_tri.step = 1
    x1 = p_ref.numpy().copy()
    g1 = g0.copy()
    s1 = _two_stage_reduce_ref(x1, g1, g0, st_ref.s_prev.numpy(), st_ref.p.numpy(), block_size=16)
    cp1, cg1, sc1, pd1, rb1 = triton_scalar_control([float(v) for v in s1], 1e4, st_tri, 16, u)
    dx_ref1, _ = fused.torch_fused_step(p_ref, torch.tensor(g1, dtype=torch.float64), 1e4, st_ref)
    assert rb1 == 1 and pd1 == 0.0 and cp1 == 0.0 and cg1 == -1.0
    step_tri1 = sc1 * (st_tri.gamma_0 * (cg1 * g0))
    assert float(np.linalg.norm(step_tri1 - st_ref.s_prev.numpy())) < 1e-10
    assert float(np.linalg.norm((step_tri1 - s_act0.numpy()) - dx_ref1.numpy())) < 1e-10
