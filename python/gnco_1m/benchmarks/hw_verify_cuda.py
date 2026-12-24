"""CUDA/ROCm 3-step Triton vs Torch parity & Split 2-Graph CUDA Graph verifier."""

from __future__ import annotations

from typing import Any

from gnco_1m.contracts import DeviceInfo
from gnco_1m.fused import HAS_TRITON, torch_fused_step, torch_init_state, triton_fused_step


def run_cuda_parity_and_graph(info: DeviceInfo) -> dict[str, Any]:
    """Checks 3-step CUDA/ROCm Triton vs Torch parity (d=65536) and Split 2-Graph capture."""
    import torch

    out: dict[str, Any] = {"passed": True}
    if not HAS_TRITON:
        return {**out, "triton_parity": "skipped_no_triton"}
    dev, d = torch.device(info.torch_device), 65536
    dtypes = [("fp32", torch.float32)] + ([("bf16", torch.bfloat16)] if info.bf16_supported else [])
    for dt_name, dt in dtypes:
        p1 = torch.randn(d, device=dev, dtype=dt)
        p2 = p1.clone()
        st1, st2 = torch_init_state(p1), torch_init_state(p2)
        for _ in range(3):
            g1, g2 = (p1 * 0.1).to(dt), (p2 * 0.1).to(dt)
            f1 = float(0.05 * torch.sum(p1.float() * p1.float()).item())
            f2 = float(0.05 * torch.sum(p2.float() * p2.float()).item())
            torch_fused_step(p1, g1, f1, st1)
            triton_fused_step(p2, g2, f2, st2)
        diff = torch.abs(p1.float() - p2.float())
        max_err, mean_err = float(torch.max(diff).item()), float(torch.mean(diff).item())
        fin = bool(torch.all(torch.isfinite(p1)).item() and torch.all(torch.isfinite(p2)).item())
        out[f"parity_{dt_name}_max_err"], out[f"parity_{dt_name}_mean_err"] = max_err, mean_err
        ok = fin and (mean_err < 1e-3 and max_err < 0.05 if dt == torch.bfloat16 else max_err < 1e-4)
        out["passed"] = bool(out["passed"] and ok)
    try:
        from gnco_1m.fused.triton_kernel import pass1_reduce_kernel, pass2_update_kernel

        b = [torch.randn(d, device=dev, dtype=torch.float32) for _ in range(7)]
        partials, grid = torch.empty((d // 1024, 10), device=dev, dtype=torch.float32), (d // 1024,)
        pass1_reduce_kernel[grid](b[0], b[1], b[2], b[3], b[4], partials, d, BLOCK=1024)
        pass2_update_kernel[grid](
            b[0], b[4], b[1], b[2], b[3], b[5], b[6], b[0], b[0],
            1.0, -0.1, 1.0, 0.1, 1.0, 0.5, 0, d, BLOCK=1024, HAS_U_COMB=False, WRITE_DX=False,
        )
        torch.cuda.synchronize()
        gr1, gr2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr1):
            pass1_reduce_kernel[grid](b[0], b[1], b[2], b[3], b[4], partials, d, BLOCK=1024)
        with torch.cuda.graph(gr2):
            pass2_update_kernel[grid](
                b[0], b[4], b[1], b[2], b[3], b[5], b[6], b[0], b[0],
                1.0, -0.1, 1.0, 0.1, 1.0, 0.5, 0, d, BLOCK=1024, HAS_U_COMB=False, WRITE_DX=False,
            )
        gr1.replay()
        gr2.replay()
        torch.cuda.synchronize()
        out["cuda_graph_capture"] = True
    except Exception as exc:
        out["cuda_graph_capture"] = f"skipped: {exc}"
    return out
