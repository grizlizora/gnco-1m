"""SciPy optimize.minimize drop-in method (zero O(d) FD loop) and zero-copy DLPack bridge (K6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import OptimizeResult

from gnco_1m.contracts import FloatArray, OptimizerConfig, validate_vector
from gnco_1m.optimizer import GNCO1M
from gnco_1m.spsa_subspace import SubspaceSpsaController


def from_dlpack_1d(tensor: Any) -> FloatArray:
    """Zero-copy import from any DLPack-supporting array/tensor (NumPy, PyTorch, JAX, CuPy)."""
    arr: Any = np.from_dlpack(tensor)
    if arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"] and arr.ndim == 1:
        if not np.all(np.isfinite(arr)):
            raise ValueError("DLPack tensor contains NaN/Inf")
        out: FloatArray = arr
        return out
    return validate_vector(np.asarray(arr.ravel(), dtype=np.float64), name="dlpack_tensor")


def to_dlpack_1d(vec: FloatArray) -> Any:
    """Exports a validated 1D float64 vector as a zero-copy DLPack capsule."""
    arr = validate_vector(vec, name="vec")
    return arr.__dlpack__()


def _spsa_grad(fun: Callable[[FloatArray], float], x: FloatArray, rng: np.random.Generator) -> FloatArray:
    """O(1)-eval vectorized Rademacher SPSA directional gradient estimate (never O(d) Python loop)."""
    h = float(np.finfo(np.float64).eps ** (1.0 / 3.0)) * max(1.0, float(np.linalg.norm(x)))
    delta = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=x.shape[0])
    fp = float(fun(x + h * delta))
    fm = float(fun(x - h * delta))
    return np.ascontiguousarray(((fp - fm) / (2.0 * h)) * delta, dtype=np.float64)


def gnco1m_minimize(
    fun: Callable[..., Any],
    x0: FloatArray,
    args: tuple[Any, ...] = (),
    jac: Callable[..., FloatArray] | bool | None = None,
    hessp: Callable[..., FloatArray] | None = None,
    max_evals: int = 500,
    seed: int = 42,
    eps_overhead: float = 0.05,
    subspace_spsa: bool = False,
    **_: Any,
) -> OptimizeResult:
    """Custom method for `scipy.optimize.minimize(fun, x0, method=gnco1m_minimize, jac=...)`."""
    x_init = validate_vector(np.asarray(x0, dtype=np.float64), name="x0")
    spsa_rng = np.random.default_rng(seed ^ 0x9E3779B9)
    spsa_ctrl = SubspaceSpsaController(x_init.shape[0], seed=seed) if subspace_spsa else None
    # Account honestly for 2 extra evals per step when SPSA fallback is used.
    effective_budget = max_evals if (jac is True or callable(jac)) else max(1, max_evals // 3)

    def fun_and_grad(x: FloatArray) -> tuple[float, FloatArray]:
        if jac is True:
            f_val, g_val = fun(x, *args)
            return float(f_val), validate_vector(np.asarray(g_val, dtype=np.float64))
        f_val = float(fun(x, *args))
        if callable(jac):
            g_val = validate_vector(np.asarray(jac(x, *args), dtype=np.float64))
        elif spsa_ctrl is not None:
            g_val = spsa_ctrl.estimate_grad(lambda z: float(fun(z, *args)), x)
        else:
            g_val = _spsa_grad(lambda z: float(fun(z, *args)), x, spsa_rng)
        return f_val, g_val

    hvp_fn = None
    if callable(hessp):
        def _hvp(x: FloatArray, v: FloatArray) -> FloatArray:
            return validate_vector(np.asarray(hessp(x, v, *args), dtype=np.float64))
        hvp_fn = _hvp

    cfg = OptimizerConfig(seed=seed, max_evals=effective_budget, eps_overhead=eps_overhead)
    res = GNCO1M(cfg).minimize(fun_and_grad, x_init, hvp_fn=hvp_fn)
    reported_evals = res.evals if (jac is True or callable(jac)) else min(max_evals, res.evals * 3)
    return OptimizeResult(
        x=res.x,
        fun=res.fun,
        success=bool(np.isfinite(res.fun)),
        nfev=reported_evals,
        nit=len(res.diagnostics),
        message=f"GNCO-1M completed in {reported_evals} evals (rss={res.peak_rss_bytes}B)",
        certificate=res.certificate,
    )
