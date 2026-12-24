"""4-tier honest shifted+rotated benchmark suite, SOTA baselines, CEC2013 bridge, and ablation."""

from gnco_1m.benchmarks.adversarial import (
    bf16_swamping_trap,
    curved_hairpin_bridge,
    ill_conditioned_quadratic,
    strict_saddle_trap,
    wide_vs_deep_trap,
)
from gnco_1m.benchmarks.cec2013 import CEC2013Function
from gnco_1m.benchmarks.harness import (
    compare_on_problem,
    run_ablation_study,
    run_benchmark_suite,
    run_multi_regime_ablation,
)
from gnco_1m.benchmarks.landscapes import (
    BenchmarkProblem,
    lennard_jones_cluster,
    matrix_sensing_problem,
    shifted_rotated_ackley,
    shifted_rotated_griewank,
    shifted_rotated_rastrigin,
    shifted_rotated_rosenbrock,
)
from gnco_1m.benchmarks.ml_hooks import make_cifar10_mini_workload, make_nanogpt_mini_workload
from gnco_1m.benchmarks.transforms import (
    OrthogonalShiftTransform,
    assert_honest_transform,
    make_honest_transform,
)

__all__ = [
    "BenchmarkProblem",
    "CEC2013Function",
    "OrthogonalShiftTransform",
    "assert_honest_transform",
    "bf16_swamping_trap",
    "compare_on_problem",
    "curved_hairpin_bridge",
    "ill_conditioned_quadratic",
    "lennard_jones_cluster",
    "make_cifar10_mini_workload",
    "make_honest_transform",
    "make_nanogpt_mini_workload",
    "matrix_sensing_problem",
    "run_ablation_study",
    "run_benchmark_suite",
    "run_multi_regime_ablation",
    "shifted_rotated_ackley",
    "shifted_rotated_griewank",
    "shifted_rotated_rastrigin",
    "shifted_rotated_rosenbrock",
    "strict_saddle_trap",
    "wide_vs_deep_trap",
]
