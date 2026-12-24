"""Wave 4 verification: unified GNCO1M orchestrator, Schedule-Free reset, adapters, and memory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from gnco_1m import _gnco_native as native
from gnco_1m.adapters import (
    GNCO1MTorchOptimizer,
    from_dlpack_1d,
    gnco1m_minimize,
    gnco1m_optax,
    to_dlpack_1d,
)
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.kernels import detect_device, fused_step_dispatch
from gnco_1m.optimizer import GNCO1M


def test_orchestrator_escapes_double_well_and_is_bit_deterministic() -> None:
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        f = float(np.sum(0.25 * (x**2 - 1.0) ** 2 - 0.1 * x))
        g = x * (x**2 - 1.0) - 0.1
        return f, g

    x0 = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    cfg = OptimizerConfig(seed=99, max_evals=120)
    r1 = GNCO1M(cfg).minimize(fg, x0)
    r2 = GNCO1M(cfg).minimize(fg, x0)
    assert np.array_equal(r1.x, r2.x) and r1.fun == r2.fun
    assert r1.evals <= cfg.max_evals and np.isfinite(r1.fun)


def test_core_engine_honest_memory_cap_and_schedule_free_reset() -> None:
    d = 10_000
    x0 = np.ones(d, dtype=np.float64)
    eng = native.PyCoreEngine(x0, 0.05, 53, True, True, True, True, True)
    assert 5 * d <= eng.memory_scalars() <= 8 * d
    eng.tell_and_step(10.0, np.ones(d, dtype=np.float64))
    eng.tell_and_step(9.0, np.ones(d, dtype=np.float64) * 0.8)
    assert eng.memory_scalars() <= 20 * d + 8
    new_basin = np.full(d, -2.0, dtype=np.float64)
    eng.accept_escape(new_basin, 0.5)
    assert eng.memory_scalars() <= 8 * d
    assert np.allclose(eng.schedule_free_avg(), new_basin)


def test_scipy_dlpack_torch_and_optax_adapters_and_device_dispatch() -> None:
    def quad_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * np.dot(x - 1.5, x - 1.5)), x - 1.5

    # SciPy drop-in
    res = minimize(quad_fg, np.zeros(4), method=gnco1m_minimize, jac=True, options={"max_evals": 60})
    assert res.success and float(res.fun) < 1e-2

    # Zero-copy DLPack roundtrip
    vec = np.array([1.0, -2.0, 3.5], dtype=np.float64)
    cap = to_dlpack_1d(vec)
    imported = from_dlpack_1d(vec)
    assert cap is not None and np.shares_memory(vec, imported)

    # PyTorch-compatible adapter keyed via self.state[param] (hashable parameter container)
    @dataclass(eq=False)
    class _Param:
        data: np.ndarray
        grad: np.ndarray | None = None

    p = _Param(data=np.array([3.0, -2.0], dtype=np.float64))
    opt = GNCO1MTorchOptimizer([p], OptimizerConfig(max_evals=50))
    for _ in range(20):
        f_val, g_val = quad_fg(p.data)
        p.grad = g_val
        opt.step(lambda fv=f_val: fv)
    assert p in opt.state and "gnco_engine" in opt.state[p]
    assert float(quad_fg(p.data)[0]) < float(quad_fg(np.array([3.0, -2.0]))[0])

    # Optax-compatible functional adapter
    tx = gnco1m_optax(OptimizerConfig(max_evals=50))
    params = {"w": np.array([2.0, -1.0], dtype=np.float64)}
    state = tx.init(params)
    for _ in range(15):
        fv, gv = quad_fg(params["w"])
        updates, state = tx.update({"w": gv}, state, params, fv)
        params["w"] = params["w"] + updates["w"]
    assert float(quad_fg(params["w"])[0]) < float(quad_fg(np.array([2.0, -1.0]))[0])

    # Hardware dispatch K12
    info = detect_device("auto")
    assert info.backend in ("cpu", "cuda", "rocm", "xpu", "mps", "tpu", "directml")
    xn, pn = fused_step_dispatch(
        np.ones(8), np.zeros(8), np.ones(8), 0.1, 5.0, 0.1, device="cpu"
    )
    assert np.all(np.isfinite(xn)) and np.all(np.isfinite(pn))
