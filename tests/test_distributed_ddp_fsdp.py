"""tests: world_size=1, 2-rank gloo parity/DDP/NaN-consensus/DTensor."""

from __future__ import annotations

import os
import socket

import pytest

from gnco_1m.adapters.distributed_torch import GNCO1MDistributedOptimizer
from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.fused import HAS_TORCH, state_nbytes


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_tiny_net(seed: int) -> object:
    import torch

    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(16, 24), torch.nn.GELU(), torch.nn.Linear(24, 16), torch.nn.LayerNorm(16),
    )


def _dist_worker(rank: int, world_size: int, port: int) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # 1) 2-rank loopback parity vs 1-rank + ~2x per-rank state sharding
        ref_net, dist_net = _build_tiny_net(301), _build_tiny_net(301)
        cfg = OptimizerConfig(seed=42)
        opt_ref = GNCO1MTorchOptimizer(ref_net.parameters(), cfg, lr=2e-2, weight_decay=0.01, stochastic=True)  # type: ignore[attr-defined]
        opt_d = GNCO1MDistributedOptimizer(
            dist_net.parameters(), cfg, lr=2e-2, weight_decay=0.01, stochastic=True, grad_sync="reduce_owner",  # type: ignore[attr-defined]
        )
        gen = torch.Generator().manual_seed(302)
        for _ in range(4):
            x_full, y_full = torch.randn((8, 16), generator=gen), torch.randn((8, 16), generator=gen)
            opt_ref.zero_grad()
            ((ref_net(x_full) - y_full) ** 2).mean().backward()  # type: ignore[operator]
            opt_ref.step()
            sl = slice(rank * 4, (rank + 1) * 4)
            opt_d.zero_grad()
            ((dist_net(x_full[sl]) - y_full[sl]) ** 2).mean().backward()  # type: ignore[operator]
            opt_d.step()
        for pr, pd in zip(ref_net.parameters(), dist_net.parameters(), strict=True):  # type: ignore[attr-defined]
            assert float((pr.detach() - pd.detach()).abs().max().item()) < 1e-5
        ref_bytes, diag = state_nbytes(opt_ref.state), opt_d.collect_diagnostics()
        assert diag["local_state_bytes"] < 0.65 * ref_bytes and abs(diag["total_state_bytes"] - ref_bytes) <= 8.0

        # 2) Real DDP integration (grad_sync="none")
        ddp_net = DDP(_build_tiny_net(303))  # type: ignore[arg-type]
        opt_ddp = GNCO1MDistributedOptimizer(ddp_net.parameters(), cfg, lr=2e-2, stochastic=True)
        x_r = torch.randn((4, 16), generator=torch.Generator().manual_seed(304 + rank))
        l0 = float((ddp_net(x_r) ** 2).mean().item())
        for _ in range(5):
            opt_ddp.zero_grad()
            (ddp_net(x_r) ** 2).mean().backward()
            opt_ddp.step()
        assert float((ddp_net(x_r) ** 2).mean().item()) < l0

        # 3) Asymmetric NaN grad rank-consensus (strict=True & strict=False, zero deadlock)
        for strict in (True, False):
            pa, pb = torch.nn.Parameter(torch.ones((8, 8))), torch.nn.Parameter(torch.ones((8, 8)))
            opt_n = GNCO1MDistributedOptimizer([pa, pb], cfg, lr=2e-2, stochastic=True, strict_finite_consensus=strict)
            pa.grad = torch.full((8, 8), float("nan")) if rank == 1 else torch.ones((8, 8)) * 0.1
            pb.grad = torch.ones((8, 8)) * 0.1
            opt_n.step()
            assert bool(torch.isfinite(pa).all()) and bool(torch.isfinite(pb).all())
            delta_b = float((pb.detach() - 1.0).abs().max().item())
            assert (delta_b == 0.0) if strict else (delta_b > 0.0)

        # 4) 2-rank DTensor (Shard(0)) gather_owner parity + local_fallback
        mesh, g_m = init_device_mesh("cpu", (world_size,)), torch.Generator().manual_seed(309)
        w0 = torch.randn((16, 16), generator=g_m)
        gw = torch.randn((16, 16), generator=g_m) * torch.linspace(5.0, 0.2, 16).unsqueeze(1)
        b0, gb = torch.randn((16,), generator=g_m), torch.randn((16,), generator=g_m)
        w_ref, b_ref = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(b0.clone())
        w_ref.grad, b_ref.grad = gw.clone(), gb.clone()
        GNCO1MTorchOptimizer([w_ref, b_ref], cfg, lr=2e-2, stochastic=True).step()
        dw = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(0)]))
        db = torch.nn.Parameter(distribute_tensor(b0.clone(), mesh, [Shard(0)]))
        dw.grad = distribute_tensor(gw.clone(), mesh, [Shard(0)])
        db.grad = distribute_tensor(gb.clone(), mesh, [Shard(0)])
        GNCO1MDistributedOptimizer([dw, db], cfg, lr=2e-2, stochastic=True, dtensor_2d_mode="gather_owner").step()
        assert float((dw.full_tensor() - w_ref.detach()).abs().max().item()) < 1e-5
        assert float((db.full_tensor() - b_ref.detach()).abs().max().item()) < 1e-5
        dw_lf = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(0)]))
        dw_lf.grad = distribute_tensor(gw.clone(), mesh, [Shard(0)])
        GNCO1MDistributedOptimizer([dw_lf], cfg, lr=2e-2, stochastic=True, dtensor_2d_mode="local_fallback").step()
        assert bool(torch.isfinite(dw_lf.full_tensor()).all())
    finally:
        dist.destroy_process_group()


def test_world_size_1_passthrough_zero_dist_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """When uninitialized (world_size=1), GNCO1MDistributedOptimizer makes 0 dist.* calls."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch
    import torch.distributed as dist

    def _forbid(*_a: object, **_k: object) -> None:
        raise AssertionError("dist collective forbidden when world_size == 1")

    monkeypatch.setattr(dist, "all_reduce", _forbid)
    monkeypatch.setattr(dist, "broadcast", _forbid)
    p1 = torch.nn.Parameter(torch.randn((16, 16), generator=torch.Generator().manual_seed(300)))
    p2 = torch.nn.Parameter(p1.detach().clone())
    g = torch.randn((16, 16), generator=torch.Generator().manual_seed(301))
    p1.grad, p2.grad = g.clone(), g.clone()
    GNCO1MDistributedOptimizer([p1], OptimizerConfig(seed=42), lr=2e-2, stochastic=True).step()
    GNCO1MTorchOptimizer([p2], OptimizerConfig(seed=42), lr=2e-2, stochastic=True).step()
    assert float((p1.detach() - p2.detach()).abs().max().item()) == 0.0


def test_two_rank_gloo_parity_ddp_nan_and_dtensor() -> None:
    """2-rank gloo suite: Mini-GPT parity, ~2x VRAM sharding, DDP, NaN consensus, DTensor."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip("gloo backend unavailable")
    mp.spawn(_dist_worker, args=(2, _free_port()), nprocs=2, join=True)
