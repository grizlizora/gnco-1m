"""final zero-defect audit regression tests (Rust, escapes/Cardano, Remez, dist_gram INT8)."""

from __future__ import annotations

import math
import os
import socket

import numpy as np
import pytest

from gnco_1m import _gnco_native as native
from gnco_1m.adapters.distributed_torch import GNCO1MDistributedOptimizer
from gnco_1m.contracts import FloatArray, OptimizerConfig
from gnco_1m.fused import HAS_TORCH, QuantizedTensor
from gnco_1m.fused.stochastic_torch import polar_express_remez3_fast_torch, remez3_schedule_py, stochastic_torch_step
from gnco_1m.homotopy_anneal import kibble_zurek_cardano_spawn, solve_cubic_cardano_real
from gnco_1m.optimizer import GNCO1M


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_small_and_extreme_eta() -> None:
    """1: pairwise_l2_norm([1e-200]) > 0, CoreEngine(x=1e300, g=1e-10) & c=1e200 kinetic finite."""
    nrm = native.pairwise_l2_norm(np.array([1e-200], dtype=np.float64))
    assert nrm > 0.0 and abs(nrm - 1e-200) / 1e-200 < 1e-12
    assert native.pairwise_l2_norm(np.zeros(4, dtype=np.float64)) == 0.0

    eng = native.PyCoreEngine(np.array([1e300], dtype=np.float64), 0.05, 53, True, True, True, True, True)
    buf = np.empty(1, dtype=np.float64)
    s1 = eng.tell_and_step_into(1e100, np.array([1e-10], dtype=np.float64), buf, 2)
    assert math.isfinite(s1[4]) and bool(np.all(np.isfinite(buf)))

    ledger = native.PyEnergyLedger(1.0, 0.0)
    step, p_new, kin, _ = ledger.conformal_step(
        np.array([2.0, 0.0], dtype=np.float64), np.array([0.0, 0.0], dtype=np.float64), 0.1, 1e200, 0.0, 0.0
    )
    assert math.isfinite(kin) and all(math.isfinite(v) for v in step) and all(math.isfinite(v) for v in p_new)


def test_valueerror_and_cardano_nan() -> None:
    """2: GNCO1M survives ValueError in eval_only_fn (SF polish + escape); Cardano yields 0 NaN."""
    def _fg(x: FloatArray) -> tuple[float, FloatArray]:
        return float(0.5 * np.dot(x, x) + 1.5 * np.sum(np.sin(2 * x))), np.ascontiguousarray(x + 3 * np.cos(2 * x))

    def _bad_eval(_x: FloatArray) -> float:
        raise ValueError("domain error in eval_only_fn")

    res = GNCO1M(OptimizerConfig(seed=42, max_evals=20, eps_overhead=0.5)).minimize(
        _fg, np.array([1.1, -0.9, 0.7, -1.2], dtype=np.float64), eval_only_fn=_bad_eval,
    )
    assert math.isfinite(res.fun) and bool(np.all(np.isfinite(res.x)))

    for coeffs in ((1e-10, 1e200, 1e200, 1e200), (float("nan"), 1.0, 1.0, 1.0), (1.0, float("inf"), 0.0, 0.0)):
        roots = solve_cubic_cardano_real(*coeffs)
        assert all(math.isfinite(r) for r in roots)
    sp = kibble_zurek_cardano_spawn(
        np.ones(4), np.ones(4), g1=1e300, lam1=1e300, c3=1e300, c4=1e-10, gi=float("inf"), dlam_dlnsigma=-1.0
    )
    assert not sp.triggered and bool(np.all(np.isfinite(sp.branch_plus))) and bool(np.all(np.isfinite(sp.branch_minus)))


def test_remez_nan_and_huge_finite() -> None:
    """3: polar_express_remez3_fast_torch & stochastic_torch_step survive Inf/NaN and 1e25."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch

    u = float(torch.finfo(torch.float32).eps)
    coeffs = remez3_schedule_py(8, tau_noise=0.1, k_iters=4, u=u, safety=1.0)
    clean = torch.randn((8, 16), generator=torch.Generator().manual_seed(221))
    clean = clean * torch.linspace(5.0, 0.2, 8).unsqueeze(1)
    q_ref = polar_express_remez3_fast_torch(clean, coeffs, u)
    q_huge = polar_express_remez3_fast_torch(clean * 1e25, coeffs, u)
    assert bool(torch.isfinite(q_huge).all()) and float((q_huge - q_ref).abs().max().item()) < 1e-5
    for bad in (float("nan"), float("inf"), float("-inf")):
        m_bad = clean.clone()
        m_bad[0, 0] = bad
        q_bad = polar_express_remez3_fast_torch(m_bad, coeffs, u)
        assert bool(torch.isfinite(q_bad).all()) and float(q_bad.abs().max().item()) == 0.0

    for g_val in (clean * 1e25, torch.full_like(clean, float("nan")), torch.full_like(clean, float("inf"))):
        p = torch.nn.Parameter(torch.ones((8, 16), dtype=torch.float32))
        st: dict[str, object] = {}
        stochastic_torch_step(p, g_val, st, lr=2e-2, weight_decay=0.01)
        assert bool(torch.isfinite(p).all())


def _dist_int8_worker(rank: int, world_size: int, port: int) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        sub_pg = dist.new_group([0, 1])
        w0 = torch.randn((16, 32), generator=torch.Generator().manual_seed(222))
        dw = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(0)]))
        opt = GNCO1MDistributedOptimizer(
            [dw], OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.01, stochastic=True,
            state_quant="int8", process_group=sub_pg, strict_finite_consensus=False, dtensor_2d_mode="dist_gram",
        )
        g_ok = torch.randn((16, 32), generator=torch.Generator().manual_seed(223))
        g_ok = g_ok * torch.linspace(5.0, 0.2, 16).unsqueeze(1)
        dw.grad = distribute_tensor(g_ok, mesh, [Shard(0)])
        opt.step()
        st = opt.state[dw]["stoch_state"]
        assert isinstance(st.m, QuantizedTensor), f"expected QuantizedTensor, got {type(st.m)}"
        assert bool(torch.isfinite(dw._local_tensor).all())

        # Asymmetric NaN on rank 1 -> deadlock-free skip & finite local shard
        snap = dw._local_tensor.detach().clone()
        dg_bad = distribute_tensor(g_ok.clone(), mesh, [Shard(0)])
        if rank == 1:
            dg_bad._local_tensor[0, 0] = float("nan")
        dw.grad = dg_bad
        opt.step()
        assert bool(torch.isfinite(dw._local_tensor).all()) and bool(torch.equal(dw._local_tensor, snap))

        # Subgroup non-DTensor broadcast works with global_rank mapping
        reg = torch.nn.Parameter(torch.ones((8, 8)))
        reg.grad = torch.ones((8, 8)) * 0.1
        opt_sub = GNCO1MDistributedOptimizer(
            [reg], OptimizerConfig(seed=42), lr=2e-2, stochastic=True, process_group=sub_pg, grad_sync="reduce_owner",
        )
        opt_sub.step()
        assert bool(torch.isfinite(reg).all()) and float((reg.detach() - 1.0).abs().max().item()) > 0.0
    finally:
        dist.destroy_process_group()


def test_gram_int8_and_subgroup() -> None:
    """4: 2-rank gloo dist_gram with state_quant='int8' uses QuantizedTensor + subgroup safety."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip("gloo backend unavailable")
    mp.spawn(_dist_int8_worker, args=(2, _free_port()), nprocs=2, join=True)
