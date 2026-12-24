"""Cross-OS hardware dispatch across NVIDIA/ROCm/TPU/XPU/MPS/DirectML/CPU (K12)."""

from __future__ import annotations

import numpy as np

from gnco_1m import _gnco_native as native
from gnco_1m.contracts import DeviceInfo, DeviceKind, FloatArray, validate_vector
from gnco_1m.kernels.hardware import probe_device_info

__all__ = ["detect_device", "fused_step_dispatch", "probe_device_info"]


def detect_device(requested: DeviceKind = "auto") -> DeviceInfo:
    """Detects available hardware with zero hardcoded .cuda() assumptions (K12)."""
    return probe_device_info(requested)


def fused_step_dispatch(
    x: FloatArray,
    p: FloatArray,
    grad: FloatArray,
    dt: float,
    c_speed: float,
    xi_damp: float,
    device: DeviceKind = "auto",
) -> tuple[FloatArray, FloatArray]:
    """Single-pass relativistic conformal leapfrog dispatched to GPU/XPU/MPS or Rust CPU."""
    xv = validate_vector(x, name="x")
    pv = validate_vector(p, expected_dim=xv.shape[0], name="p")
    gv = validate_vector(grad, expected_dim=xv.shape[0], name="grad")
    info = probe_device_info(device)

    if info.backend in ("cuda", "rocm") and info.triton_available:
        from gnco_1m.kernels.triton_step import triton_fused_leapfrog

        return triton_fused_leapfrog(xv, pv, gv, dt, c_speed, xi_damp)

    if info.backend in ("cuda", "rocm", "mps", "xpu", "directml") and info.torch_available:
        import torch

        if info.backend == "directml":
            import torch_directml  # type: ignore[import-not-found]

            dev = torch_directml.device()
        else:
            dev = torch.device(info.torch_device)
        xt = torch.as_tensor(xv, dtype=torch.float32, device=dev)
        pt = torch.as_tensor(pv, dtype=torch.float32, device=dev)
        gt = torch.as_tensor(gv, dtype=torch.float32, device=dev)
        damp = float(np.exp(-max(xi_damp, 0.0) * dt))
        pt = damp * pt - dt * gt
        p_sq = torch.dot(pt, pt)
        gamma = torch.sqrt(1.0 + p_sq / max(c_speed * c_speed, 1e-12))
        xt = xt + (dt / gamma) * pt
        return (
            np.ascontiguousarray(xt.cpu().numpy(), dtype=np.float64),
            np.ascontiguousarray(pt.cpu().numpy(), dtype=np.float64),
        )

    ledger = native.PyEnergyLedger(0.0, 1.0)
    step_list, p_new_list, _, _ = ledger.conformal_step(pv, gv, dt, c_speed, 0.0, xi_damp)
    return (
        np.ascontiguousarray(xv + np.asarray(step_list, dtype=np.float64), dtype=np.float64),
        np.ascontiguousarray(np.asarray(p_new_list, dtype=np.float64), dtype=np.float64),
    )
