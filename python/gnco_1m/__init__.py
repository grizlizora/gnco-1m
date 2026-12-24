"""GNCO-1M: O(d)-memory deterministic global non-convex optimizer."""

from gnco_1m import _gnco_native as _gnco_native
from gnco_1m.contracts import (
    DeviceInfo,
    DualCertificate,
    OptimizationResult,
    OptimizerConfig,
    OracleBudget,
    PuzzleAblation,
    StepDiagnostics,
    validate_vector,
)
from gnco_1m.optimizer import GNCO1M

__all__ = [
    "GNCO1M",
    "DeviceInfo",
    "DualCertificate",
    "OptimizationResult",
    "OptimizerConfig",
    "OracleBudget",
    "PuzzleAblation",
    "StepDiagnostics",
    "validate_vector",
]
