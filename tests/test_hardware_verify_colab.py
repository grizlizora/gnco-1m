"""verification: universal hardware probe, TPU-safe JAX BF16, verify-hw & Colab."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from gnco_1m import fused
from gnco_1m.kernels import hardware as hw_mod
from gnco_1m.kernels.hardware import probe_device_info


def test_probe_device_info_live_and_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check 1: probe_device_info on live machine + mocked rocm, xpu (no fp64), tpu & directml."""
    live = probe_device_info("auto")
    assert live.backend in ("cpu", "cuda", "rocm", "xpu", "mps", "tpu", "directml")
    assert isinstance(live.fp64_supported, bool) and isinstance(live.bf16_supported, bool)

    base_caps = {
        "cuda": False, "rocm": False, "xpu": False, "mps": False,
        "cuda_name": "AMD Instinct MI300X", "cuda_bf16": True,
        "xpu_name": "Intel Arc A770", "xpu_fp64": False, "mps_bf16": True,
    }
    monkeypatch.setattr(hw_mod, "_has_mod", lambda name: name in ("torch", "jax", "triton", "torch_directml"))

    # Mock AMD ROCm
    monkeypatch.setattr(hw_mod, "_probe_torch_caps", lambda _ok: {**base_caps, "rocm": True})
    monkeypatch.setattr(hw_mod, "_probe_tpu_info", lambda _ok: (False, "cpu", "cpu"))
    info_rocm = probe_device_info("auto")
    assert info_rocm.backend == "rocm" and info_rocm.vendor == "amd"
    assert info_rocm.fp64_supported and info_rocm.bf16_supported and info_rocm.torch_device == "cuda:0"

    # Mock Google TPU
    monkeypatch.setattr(hw_mod, "_probe_torch_caps", lambda _ok: dict(base_caps))
    monkeypatch.setattr(hw_mod, "_probe_tpu_info", lambda _ok: (True, "tpu", "TPU v5e"))
    info_tpu = probe_device_info("auto")
    assert info_tpu.backend == "tpu" and info_tpu.vendor == "google"
    assert (not info_tpu.fp64_supported) and info_tpu.bf16_supported and info_tpu.jax_platform == "tpu"

    # Mock Intel XPU (has_fp64=False)
    monkeypatch.setattr(hw_mod, "_probe_tpu_info", lambda _ok: (False, "cpu", "cpu"))
    monkeypatch.setattr(hw_mod, "_probe_torch_caps", lambda _ok: {**base_caps, "xpu": True, "xpu_fp64": False})
    info_xpu = probe_device_info("auto")
    assert info_xpu.backend == "xpu" and info_xpu.vendor == "intel"
    assert (not info_xpu.fp64_supported) and info_xpu.bf16_supported and info_xpu.torch_device == "xpu:0"

    # Mock DirectML
    monkeypatch.setattr(hw_mod, "_probe_torch_caps", lambda _ok: dict(base_caps))
    monkeypatch.setattr(hw_mod, "_probe_directml", lambda: (True, "privateuseone:0"))
    info_dml = probe_device_info("auto")
    assert info_dml.backend == "directml" and info_dml.torch_device == "privateuseone:0"
    assert (not info_dml.fp64_supported) and (not info_dml.bf16_supported)


def test_tpu_safe_jax_bf16_work_state_and_zero_callbacks() -> None:
    """Check 2: JAX BF16 keeps state in float32, returns bfloat16 step, 0 host callbacks in jaxpr."""
    if not fused.HAS_JAX:
        pytest.skip("JAX not installed")
    import jax
    import jax.numpy as jnp

    x_bf = jnp.linspace(-1.0, 1.0, 64, dtype=jnp.bfloat16)
    g_bf = jnp.full((64,), 0.2, dtype=jnp.bfloat16)
    st = fused.jax_init_state(x_bf)
    assert st.p.dtype == jnp.float32 and st.x_sf_avg.dtype == jnp.float32
    jaxpr = jax.make_jaxpr(jax.jit(fused.jax_fused_step))(x_bf, g_bf, jnp.array(1.5, dtype=jnp.float32), st)
    js = str(jaxpr)
    assert "pure_callback" not in js and "io_callback" not in js and "host_callback" not in js
    step_out, st2 = jax.jit(fused.jax_fused_step)(x_bf, g_bf, jnp.array(1.5, dtype=jnp.float32), st)
    assert step_out.dtype == jnp.bfloat16 and st2.p.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(step_out)))


def test_cli_verify_hw_live() -> None:
    """Check 3: Live `gnco-1m verify-hw --scales 1e4 --iters 3` exits 0 with delimited JSON."""
    proc = subprocess.run(
        [sys.executable, "-m", "gnco_1m.cli", "verify-hw", "--scales", "1e4", "--iters", "3"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    out = proc.stdout
    assert "GNCO_HW_REPORT_START" in out and "GNCO_HW_REPORT_END" in out
    body = out.split("GNCO_HW_REPORT_START", 1)[1].split("GNCO_HW_REPORT_END", 1)[0].strip()
    payload: dict[str, Any] = json.loads(body)
    assert payload["status"] == "PASS" and payload["rust_native"] is True
    if payload["device"]["torch_available"]:
        assert payload["scaling"] and payload["scaling"][0]["dim"] == 10000


def test_colab_notebook_integrity() -> None:
    """Check 4: colab/gnco_1m_colab_verify.ipynb is valid nbformat v4 with 5 cells and markers."""
    nb_path = Path(__file__).resolve().parents[1] / "colab" / "gnco_1m_colab_verify.ipynb"
    assert nb_path.exists(), f"missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 5
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "gnco-1m verify-hw" in joined and "GNCO_HW_REPORT_START" in joined and "GNCO_HW_REPORT_END" in joined
