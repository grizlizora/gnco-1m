"""Zero-CPU-copy 2-pass fused optimizer kernels for JAX/XLA, PyTorch MPS/CUDA/CPU, and Triton."""

from __future__ import annotations

from gnco_1m.fused.compact_gram import (
    CompactGramState,
    apply_compact_b,
    build_compact_m,
    cauchy_schwarz_v_guard,
    frenet_coherence_step,
    push_compact_gram,
    relativistic_scale_factor_py,
)
from gnco_1m.fused.jax_kernel import HAS_JAX, FusedJaxState, jax_fused_step, jax_init_state
from gnco_1m.fused.quant_guards import soft_clamp_outlier_split
from gnco_1m.fused.spectral_device import (
    apply_2d_spectral_blend_jax,
    apply_2d_spectral_blend_torch,
    polar_express_remez3_jax,
    polar_express_remez3_torch,
    tau_mat_jax,
    tau_mat_torch,
)
from gnco_1m.fused.state_quant import (
    QuantizedTensor,
    dequantize_sqrt_uint8,
    dequantize_sym_int8,
    quantize_sqrt_uint8,
    quantize_sym_int8,
    state_nbytes,
)
from gnco_1m.fused.stochastic_quant import stochastic_quant_step
from gnco_1m.fused.stochastic_quant_batch import clear_quant_workspace, step_quant_stochastic_batch
from gnco_1m.fused.stochastic_torch_batch import (
    polar_express_remez3_batch_torch,
    stochastic_torch_group_step,
    tau_mat_batch_torch,
)
from gnco_1m.fused.torch_kernel import (
    HAS_TORCH,
    FusedTorchState,
    philox_bf16_sr_add,
    torch_fused_step,
    torch_init_state,
)
from gnco_1m.fused.triton_kernel import HAS_TRITON, _two_stage_reduce_ref, nan_fmax_amax, triton_fused_step

__all__ = [
    "HAS_JAX", "HAS_TORCH", "HAS_TRITON", "CompactGramState", "FusedJaxState", "FusedTorchState",
    "QuantizedTensor", "_two_stage_reduce_ref", "apply_2d_spectral_blend_jax", "apply_2d_spectral_blend_torch",
    "apply_compact_b", "build_compact_m", "cauchy_schwarz_v_guard", "clear_quant_workspace", "dequantize_sqrt_uint8",
    "dequantize_sym_int8", "frenet_coherence_step", "jax_fused_step", "jax_init_state",
    "philox_bf16_sr_add", "polar_express_remez3_batch_torch", "polar_express_remez3_jax",
    "polar_express_remez3_torch", "push_compact_gram", "quantize_sqrt_uint8", "quantize_sym_int8",
    "relativistic_scale_factor_py", "soft_clamp_outlier_split", "state_nbytes", "step_quant_stochastic_batch",
    "stochastic_quant_step", "stochastic_torch_group_step", "nan_fmax_amax",
    "tau_mat_batch_torch", "tau_mat_jax", "tau_mat_torch", "torch_fused_step", "torch_init_state",
    "triton_fused_step",
]
