"""Hardware dispatch and GPU/CPU kernel primitives (K12)."""

from gnco_1m.kernels.dispatch import detect_device, fused_step_dispatch, probe_device_info
from gnco_1m.kernels.triton_step import TRITON_AVAILABLE, triton_fused_leapfrog

__all__ = ["TRITON_AVAILABLE", "detect_device", "fused_step_dispatch", "probe_device_info", "triton_fused_leapfrog"]
