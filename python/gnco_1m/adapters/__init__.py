"""1-line ML drop-in adapters: PyTorch, JAX/Optax, SciPy minimize, step hooks & ecosystem interop."""

from gnco_1m.adapters.distributed_torch import GNCO1MDistributedOptimizer
from gnco_1m.adapters.ecosystem_interop import (
    HasGncoParamPolicy,
    gnco_param_groups,
    register_nullspace_post_hook,
    verify_immutable_anchors,
)
from gnco_1m.adapters.jax_adapter import OptaxState, gnco1m_optax
from gnco_1m.adapters.scipy_dlpack import from_dlpack_1d, gnco1m_minimize, to_dlpack_1d
from gnco_1m.adapters.step_hooks import PostStepHook, PreStepHook, StepTelemetry, TelemetrySink
from gnco_1m.adapters.torch_adapter import GNCO1MTorchOptimizer

__all__ = [
    "GNCO1MDistributedOptimizer",
    "GNCO1MTorchOptimizer",
    "HasGncoParamPolicy",
    "OptaxState",
    "PostStepHook",
    "PreStepHook",
    "StepTelemetry",
    "TelemetrySink",
    "from_dlpack_1d",
    "gnco1m_minimize",
    "gnco1m_optax",
    "gnco_param_groups",
    "register_nullspace_post_hook",
    "to_dlpack_1d",
    "verify_immutable_anchors",
]
