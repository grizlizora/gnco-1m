"""Universal hardware probe across NVIDIA/ROCm/TPU/XPU/MPS/DirectML/CPU."""

from __future__ import annotations

import importlib.util
import platform
from typing import Any

from gnco_1m.contracts import BackendKind, DeviceInfo, DeviceKind


def _has_mod(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _probe_mps_bf16(torch_mod: Any) -> bool:
    try:
        t = torch_mod.zeros(4, dtype=torch_mod.bfloat16, device="mps")
        return bool((t + t).dtype == torch_mod.bfloat16)
    except Exception:
        return False


def _probe_tpu_info(jax_ok: bool) -> tuple[bool, str, str]:
    if not jax_ok:
        return False, "cpu", "cpu"
    try:
        import jax

        devs = jax.devices()
        if not devs:
            return False, "cpu", "cpu"
        plat = str(getattr(devs[0], "platform", "cpu")).lower()
        name = str(getattr(devs[0], "device_kind", plat))
        return plat == "tpu", plat, name
    except Exception:
        return False, "cpu", "cpu"


def _probe_torch_caps(torch_ok: bool) -> dict[str, Any]:
    caps: dict[str, Any] = {
        "cuda": False, "rocm": False, "xpu": False, "mps": False,
        "cuda_name": "cuda", "cuda_bf16": False, "xpu_name": "xpu",
        "xpu_fp64": False, "mps_bf16": False,
    }
    if not torch_ok:
        return caps
    try:
        import torch

        if bool(torch.cuda.is_available()):
            is_rocm = getattr(torch.version, "hip", None) is not None
            caps["rocm" if is_rocm else "cuda"] = True
            try:
                caps["cuda_name"] = str(torch.cuda.get_device_name(0))
            except Exception:
                caps["cuda_name"] = "AMD ROCm GPU" if is_rocm else "NVIDIA CUDA GPU"
            bf_fn = getattr(torch.cuda, "is_bf16_supported", None)
            try:
                caps["cuda_bf16"] = bool(bf_fn()) if callable(bf_fn) else False
            except Exception:
                caps["cuda_bf16"] = False
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and bool(getattr(xpu, "is_available", lambda: False)()):
            caps["xpu"] = True
            try:
                caps["xpu_name"] = str(xpu.get_device_name(0))
            except Exception:
                caps["xpu_name"] = "Intel XPU"
            try:
                cap = xpu.get_device_capability(0)
                caps["xpu_fp64"] = bool(cap.get("has_fp64", False)) if isinstance(cap, dict) else False
            except Exception:
                caps["xpu_fp64"] = False
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and bool(mps.is_available()):
            caps["mps"] = True
            caps["mps_bf16"] = _probe_mps_bf16(torch)
    except Exception:
        pass
    return caps


def _probe_directml() -> tuple[bool, str]:
    if not _has_mod("torch_directml"):
        return False, "privateuseone:0"
    try:
        import torch_directml  # type: ignore[import-not-found]

        if bool(getattr(torch_directml, "is_available", lambda: True)()):
            return True, str(torch_directml.device())
    except Exception:
        pass
    return False, "privateuseone:0"


def probe_device_info(requested: DeviceKind = "auto") -> DeviceInfo:
    """Probes NVIDIA/ROCm/TPU/XPU/MPS/DirectML/CPU safely with zero crashes on missing libs."""
    torch_ok, jax_ok, triton_ok = _has_mod("torch"), _has_mod("jax"), _has_mod("triton")
    dml_ok, dml_dev = _probe_directml()
    caps = _probe_torch_caps(torch_ok)
    tpu_ok, jax_plat, tpu_name = _probe_tpu_info(jax_ok)
    avail: dict[BackendKind, bool] = {
        "cuda": bool(caps["cuda"]), "rocm": bool(caps["rocm"]), "tpu": tpu_ok,
        "xpu": bool(caps["xpu"]), "mps": bool(caps["mps"]), "directml": dml_ok, "cpu": True,
    }
    priority: tuple[BackendKind, ...] = ("cuda", "rocm", "tpu", "xpu", "mps", "directml", "cpu")
    backend: BackendKind = (
        next(b for b in priority if avail[b]) if requested == "auto"
        else (requested if avail.get(requested, False) else "cpu")
    )
    arch, os_name = platform.machine(), platform.system()
    meta: dict[BackendKind, tuple[bool, str, str, str, str, bool, bool]] = {
        "cuda": (triton_ok, "cuda:0", jax_plat, "nvidia", str(caps["cuda_name"]), True, bool(caps["cuda_bf16"])),
        "rocm": (triton_ok, "cuda:0", jax_plat, "amd", str(caps["cuda_name"]), True, bool(caps["cuda_bf16"])),
        "tpu": (False, "cpu", "tpu", "google", tpu_name, False, True),
        "xpu": (False, "xpu:0", jax_plat, "intel", str(caps["xpu_name"]), bool(caps["xpu_fp64"]), True),
        "mps": (False, "mps", jax_plat, "apple", "Apple Silicon MPS", False, bool(caps["mps_bf16"])),
        "directml": (False, dml_dev, jax_plat, "directml", "DirectML GPU", False, False),
        "cpu": (False, "cpu", jax_plat, "cpu", platform.processor() or arch or "cpu", True, True),
    }
    trit, tdev, jplat, vend, dname, fp64, bf16 = meta[backend]
    return DeviceInfo(
        backend=backend, arch=arch, os_name=os_name, triton_available=trit, torch_available=torch_ok,
        jax_available=jax_ok, torch_device=tdev, jax_platform=jplat, vendor=vend,
        device_name=dname, fp64_supported=fp64, bf16_supported=bf16,
    )
