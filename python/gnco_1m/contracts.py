"""Typed contracts and boundary validators shared across all GNCO-1M puzzles (K3, U5)."""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

try:
    import resource as _resource
except ImportError:
    _resource = None  # type: ignore[assignment]
resource: Any = _resource

FloatArray = NDArray[np.float64]
BackendKind = Literal["cpu", "cuda", "rocm", "xpu", "mps", "tpu", "directml"]
DeviceKind = Literal["auto", "cpu", "cuda", "rocm", "xpu", "mps", "tpu", "directml"]


@dataclass(frozen=True)
class PuzzleAblation:
    """Explicit on/off switches for GS-4 ablation of every puzzle (Gap 1..9)."""
    dual_cert: bool = True
    mountain_pass: bool = True
    structured_lift: bool = True
    wfr_dpp: bool = True
    chaos_filter: bool = True
    energy_ledger: bool = True
    phase_switcher: bool = True
    credit_amortizer: bool = True
    autodetector: bool = True
@dataclass(frozen=True)
class OptimizerConfig:
    """Scale-free configuration with zero rigid static step thresholds (K7)."""
    seed: int = 42
    max_evals: int = 1000
    eps_overhead: float = 0.05
    subspace_rank: int = 4
    swarm_particles: int = 8
    device: DeviceKind = "auto"
    mantissa_bits: int = 53
    wall_clock_cap_s: float | None = None
    ablation: PuzzleAblation = field(default_factory=PuzzleAblation)
@dataclass(frozen=True)
class DeviceInfo:
    """Resolved execution hardware metadata across NVIDIA/AMD/Intel/TPU/Apple/DirectML/CPU (K12)."""
    backend: BackendKind
    arch: str
    os_name: str
    triton_available: bool
    torch_available: bool
    jax_available: bool
    torch_device: str = "cpu"
    jax_platform: str = "cpu"
    vendor: str = "cpu"
    device_name: str = "cpu"
    fp64_supported: bool = True
    bf16_supported: bool = False
@dataclass(frozen=True)
class DualCertificate:
    """Gap 1 certified lower bound with floating-point safety margin."""
    lower_bound: float
    primal_value: float
    duality_gap: float
    fp_margin: float
    certified: bool
@dataclass(frozen=True, slots=True)
class StepDiagnostics:
    """Single-step dimensionless invariants emitted by the Rust core."""
    step: int
    loss: float
    grad_norm: float
    rayleigh_lambda: float
    chaos_chi: float
    frenet_coherence: float
    energy_ledger: float
    phase_weights: tuple[float, float, float, float, float]
    tau_glass: float
    credit_balance: float
    basin_reset: bool
@dataclass
class OracleBudget:
    """Strict evaluation counter enforcing honest 1:1 budget accounting (L4, U4)."""
    max_evals: int
    func_evals: int = 0
    grad_evals: int = 0
    hvp_evals: int = 0
    @property
    def total_evals(self) -> int:
        return self.func_evals + self.grad_evals + self.hvp_evals
    @property
    def remaining(self) -> int:
        return max(0, self.max_evals - self.total_evals)
    def charge(self, func: int = 0, grad: int = 0, hvp: int = 0) -> None:
        cost = func + grad + hvp
        if cost < 0 or self.total_evals + cost > self.max_evals:
            raise RuntimeError(f"oracle budget violation: {self.total_evals + cost} / {self.max_evals}")
        self.func_evals += func
        self.grad_evals += grad
        self.hvp_evals += hvp
@dataclass(frozen=True)
class OptimizationResult:
    """Final optimizer output, diagnostics, certificate, real RSS, and amortized ratio."""
    x: FloatArray
    fun: float
    grad_norm: float
    evals: int
    wall_seconds: float
    peak_memory_bytes: int
    certificate: DualCertificate
    diagnostics: tuple[StepDiagnostics, ...]
    seed: int
    peak_rss_bytes: int = 0
    amortized_ratio: float = 1.0
    backend_used: str = "cpu"
def process_rss_bytes() -> int:
    """Returns process peak resident set size in bytes (0 on Windows where `resource` is absent)."""
    if resource is None:
        return 0
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru if platform.system() == "Darwin" else ru * 1024)
def validate_vector(x: FloatArray, expected_dim: int | None = None, name: str = "x") -> FloatArray:
    """Enforces 1D contiguous float64 finite vector contract at module boundaries."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be non-empty 1D, got {arr.shape}")
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(f"{name} len {arr.shape[0]} != {expected_dim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN/Inf")
    return arr
