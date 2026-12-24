""".1 tests: Zero-full_tensor() distributed Gram Remez-3 & tau_mat on 2-rank gloo."""

from __future__ import annotations

import os
import socket

import pytest

from gnco_1m.adapters.distributed_gram import (
    extract_1d_shard_spec,
    polar_express_remez3_dist_torch,
    stochastic_dist_gram_step,
    tau_mat_dist_torch,
)
from gnco_1m.adapters.distributed_torch import GNCO1MDistributedOptimizer
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused import HAS_TORCH
from gnco_1m.fused.spectral_device import tau_mat_torch
from gnco_1m.fused.stochastic_torch import polar_express_remez3_fast_torch, remez3_schedule_py, stochastic_torch_step


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gather_shards(loc: object, shard_dim: int, world_size: int) -> object:
    import torch
    import torch.distributed as dist

    bufs = [torch.empty_like(loc) for _ in range(world_size)]  # type: ignore[arg-type]
    dist.all_gather(bufs, loc)
    return torch.cat(bufs, dim=shard_dim)


def _gram_worker(rank: int, world_size: int, port: int) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor, init_device_mesh

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    orig_full = DTensor.full_tensor
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        u = float(torch.finfo(torch.float32).eps)

        # 1) Poison DTensor.full_tensor to mechanically prove ZERO materialization!
        def _poison_full(self: object, *_a: object, **_k: object) -> object:
            raise AssertionError("FORBIDDEN DTensor.full_tensor() called in dist_gram mode")

        DTensor.full_tensor = _poison_full  # type: ignore[method-assign]

        for s_dim in (0, 1):
            g_m = torch.Generator().manual_seed(400 + s_dim)
            w0 = torch.randn((16, 32), generator=g_m)
            dw = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(s_dim)]))
            spec = extract_1d_shard_spec(dw)
            assert spec is not None and spec[0] == s_dim and spec[2] == (16, 32)
            opt_d = GNCO1MDistributedOptimizer(
                [dw], OptimizerConfig(seed=42), lr=2e-2, weight_decay=0.01,
                stochastic=True, dtensor_2d_mode="auto",
            )
            w_ref = torch.nn.Parameter(w0.clone())
            st_ref: dict[str, object] = {}
            for step in range(3):
                gf = torch.randn((16, 32), generator=torch.Generator().manual_seed(410 + step))
                gf = gf * torch.linspace(6.0, 0.2, 16).unsqueeze(1)
                dw.grad = distribute_tensor(gf.clone(), mesh, [Shard(s_dim)])
                opt_d.step()
                stochastic_torch_step(w_ref, gf.clone(), st_ref, lr=2e-2, weight_decay=0.01)
            assembled = _gather_shards(dw._local_tensor.detach(), s_dim, world_size)
            assert float((assembled - w_ref.detach()).abs().max().item()) < 1e-5  # type: ignore[operator]

        # 2) All 6 (shape, shard_dim) pairs: {(16,32), (32,16), (24,24)} x {Shard(0), Shard(1)}
        pg = mesh.get_group(0)
        for idx, shape in enumerate(((16, 32), (32, 16), (24, 24))):
            r_g, c_g = shape
            for s_dim in (0, 1):
                gen = torch.Generator().manual_seed(420 + idx * 10 + s_dim)
                mat = torch.randn(shape, generator=gen) * torch.linspace(6.0, 0.2, r_g).unsqueeze(1)
                d_mat = distribute_tensor(mat, mesh, [Shard(s_dim)])
                t_dist = tau_mat_dist_torch(d_mat._local_tensor, shape, s_dim, pg, u)
                t_ref = tau_mat_torch(mat, u)
                assert abs(t_dist - t_ref) < 1e-5, f"{shape} shard={s_dim}: {t_dist} vs {t_ref}"

                coeffs = remez3_schedule_py(min(r_g, c_g), tau_noise=0.1, k_iters=4, u=u, safety=1.0)
                q_loc = polar_express_remez3_dist_torch(d_mat._local_tensor, s_dim, pg, coeffs, u)
                q_full = _gather_shards(q_loc, s_dim, world_size)
                q_ref = polar_express_remez3_fast_torch(mat, coeffs, u=u)
                assert float((q_full - q_ref).abs().max().item()) < 1e-5  # type: ignore[operator]

                w_base = torch.randn(shape, generator=gen)
                p_ref = torch.nn.Parameter(w_base.clone())
                p_dist = torch.nn.Parameter(distribute_tensor(w_base.clone(), mesh, [Shard(s_dim)]))
                st_r: dict[str, object] = {}
                st_d: dict[str, object] = {}
                for k in range(3):
                    g_k = torch.randn(shape, generator=torch.Generator().manual_seed(500 + idx * 10 + k))
                    g_k = g_k * torch.linspace(5.0, 0.2, r_g).unsqueeze(1)
                    stochastic_torch_step(p_ref, g_k, st_r, lr=2e-2, weight_decay=0.01)
                    stochastic_dist_gram_step(
                        p_dist, distribute_tensor(g_k, mesh, [Shard(s_dim)]), st_d, s_dim, pg, shape, 2e-2, 0.01,
                    )
                w_full = _gather_shards(p_dist._local_tensor.detach(), s_dim, world_size)
                assert float((w_full - p_ref.detach()).abs().max().item()) < 1e-5  # type: ignore[operator]

        # 3) Adversarial: NaN/+inf on rank 1 only, all-zero/subnormal (1e-40), huge 1e35
        coeffs_16 = remez3_schedule_py(16, tau_noise=0.1, k_iters=4, u=u, safety=1.0)
        base = torch.randn((16, 16), generator=torch.Generator().manual_seed(600))
        base = base * torch.linspace(5.0, 0.2, 16).unsqueeze(1)
        for bad_val in (float("nan"), float("inf")):
            loc = distribute_tensor(base.clone(), mesh, [Shard(0)])._local_tensor.clone()
            if rank == 1:
                loc[0, 0] = bad_val
            assert tau_mat_dist_torch(loc, (16, 16), 0, pg, u) == 0.0
            q_bad = polar_express_remez3_dist_torch(loc, 0, pg, coeffs_16, u)
            assert bool(torch.isfinite(q_bad).all()) and float(q_bad.abs().max().item()) == 0.0

        for tiny in (0.0, 1e-40):
            loc_t = torch.full((8, 16), tiny, dtype=torch.float32)
            assert tau_mat_dist_torch(loc_t, (16, 16), 0, pg, u) == 0.0
            q_t = polar_express_remez3_dist_torch(loc_t, 0, pg, coeffs_16, u)
            assert bool(torch.isfinite(q_t).all()) and float(q_t.abs().max().item()) == 0.0

        loc_huge = distribute_tensor(base * 1e35, mesh, [Shard(0)])._local_tensor
        assert abs(tau_mat_dist_torch(loc_huge, (16, 16), 0, pg, u) - tau_mat_torch(base, u)) < 1e-5
        q_huge = _gather_shards(polar_express_remez3_dist_torch(loc_huge, 0, pg, coeffs_16, u), 0, world_size)
        q_base = polar_express_remez3_fast_torch(base, coeffs_16, u=u)
        assert bool(torch.isfinite(q_huge).all())  # type: ignore[arg-type]
        assert float((q_huge - q_base).abs().max().item()) < 1e-5  # type: ignore[operator]
    finally:
        DTensor.full_tensor = orig_full  # type: ignore[method-assign]
        dist.destroy_process_group()


def test_zero_materialization_6_shapes_and_adversarial() -> None:
    """2-rank gloo proof: 0 full_tensor() calls, 6 (shape, shard_dim) parity, NaN/Inf/1e35 safety."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip("gloo backend unavailable")
    mp.spawn(_gram_worker, args=(2, _free_port()), nprocs=2, join=True)
