"""Cross-hardware `gnco-1m verify-hw` report generator with TPU/OOM guards."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Prevent JAX from preallocating 75% GPU VRAM before PyTorch/Triton runs ().
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from gnco_1m.benchmarks import hw_verify_runners as _runners  # noqa: E402
from gnco_1m.contracts import DeviceInfo  # noqa: E402
from gnco_1m.fused import HAS_JAX, HAS_TORCH, HAS_TRITON  # noqa: E402
from gnco_1m.kernels.hardware import probe_device_info  # noqa: E402

_FALLBACK_MEM = 8 * (1024**3)


def parse_scales(raw: str) -> list[int]:
    """Parses comma-separated scientific/int scale list (e.g. '1e6,1e7,5e7')."""
    out = [int(float(t.strip())) for t in raw.split(",") if t.strip()]
    if any(v <= 0 for v in out):
        raise ValueError(f"scales must be positive, got {raw!r}")
    return out or [10_000]


def _git_sha() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def _device_mem_bytes(info: DeviceInfo) -> int:
    try:
        if info.backend == "tpu" and HAS_JAX:
            import jax
            return int((jax.devices()[0].memory_stats() or {}).get("bytes_limit", _FALLBACK_MEM))
        if info.backend in ("cuda", "rocm", "xpu") and HAS_TORCH:
            import torch
            mod = torch.xpu if info.backend == "xpu" else torch.cuda
            return int(mod.get_device_properties(0).total_memory)
        sysconf = getattr(os, "sysconf", None)
        return int(sysconf("SC_PAGE_SIZE") * sysconf("SC_PHYS_PAGES")) if sysconf is not None else _FALLBACK_MEM
    except Exception:
        return _FALLBACK_MEM


def _pkg_version(name: str) -> str | None:
    try:
        return str(getattr(__import__(name), "__version__", "installed"))
    except Exception:
        return None


def _run_tpu_scaling(scales: list[int], iters: int, mem_bytes: int) -> list[dict[str, Any]]:
    import jax
    import jax.numpy as jnp

    from gnco_1m.fused import jax_fused_step, jax_init_state

    rows, step_jit, f0 = [], jax.jit(jax_fused_step), jnp.array(1.0, dtype=jnp.float32)
    for d in scales:
        if d * 112 >= 0.70 * mem_bytes:
            rows.append({"dim": d, "skipped": "insufficient_mem"})
            continue
        try:
            x, g = jnp.ones((d,), dtype=jnp.bfloat16), jnp.full((d,), 0.1, dtype=jnp.bfloat16)
            u, st = step_jit(x, g, f0, jax_init_state(x))
            u.block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                u, st = step_jit(x, g, f0, st)
            u.block_until_ready()
            ms = round((time.perf_counter() - t0) * 1e3 / max(iters, 1), 4)
            rows.append({"dim": d, "dtype": "bfloat16", "backend": "jax_tpu", "gnco_ms": ms})
        except RuntimeError:
            rows.append({"dim": d, "skipped": "oom"})
    return rows


def collect_hw_report(scales: list[int], iters: int = 20, mini_gpt: bool = False) -> dict[str, Any]:
    """Collects universal hardware verification report across CUDA/ROCm/TPU/XPU/MPS/DirectML/CPU."""
    info, rust_native = probe_device_info("auto"), True
    try:
        from gnco_1m import _gnco_native as _native
        rust_native = float(_native.u_mach_for_bits(53)) > 0.0
    except Exception:
        rust_native = False
    mem_bytes = _device_mem_bytes(info)
    jax_chk = _runners.verify_jax_zero_callback(dim=1024, run_remez=(info.backend == "tpu"))
    report: dict[str, Any] = {
        "status": "PASS", "git_sha": _git_sha(), "rust_native": rust_native,
        "device": asdict(info), "mem_bytes": mem_bytes,
        "versions": {k: _pkg_version(k) for k in ("torch", "triton", "jax")},
        "checks": {"jax": jax_chk}, "scaling": [],
    }
    passed, use_trit = bool(rust_native and jax_chk.get("passed", True)), False
    if info.backend in ("cuda", "rocm") and HAS_TORCH:
        cuda_chk = _runners.run_cuda_parity_and_graph(info)
        report["checks"]["cuda_rocm"] = cuda_chk
        passed, use_trit = bool(passed and cuda_chk.get("passed", True)), HAS_TRITON
    if info.backend == "tpu" and HAS_JAX:
        report["scaling"] = _run_tpu_scaling(scales, iters, mem_bytes)
    elif HAS_TORCH:
        report["scaling"] = [
            {"dim": d, "skipped": "insufficient_mem"} if d * 112 >= 0.70 * mem_bytes
            else _runners.run_torch_scaling_entry(info.torch_device, d, iters, use_triton=use_trit)
            for d in scales
        ]
    if mini_gpt:
        from gnco_1m.benchmarks.gpu_minigpt import run_mini_gpt_benchmark
        report["mini_gpt"] = run_mini_gpt_benchmark(info.torch_device)
    report["status"] = "PASS" if passed else "FAIL"
    return report


def run_hw_verification(
    scales: list[int], iters: int = 20, output: str | None = None, mini_gpt: bool = False,
) -> int:
    """Runs hardware verification, emits delimited JSON block, and returns 0 (PASS) or 1 (FAIL)."""
    report = collect_hw_report(scales=scales, iters=iters, mini_gpt=mini_gpt)
    text = json.dumps(report, indent=2)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    print("GNCO_HW_REPORT_START\n" + text + "\nGNCO_HW_REPORT_END")
    return 0 if report["status"] == "PASS" else 1
