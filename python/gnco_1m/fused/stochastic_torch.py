"""Zero-sync GPU-native stochastic hybrid Remez-3 + Relativistic RMS engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from gnco_1m.fused.spectral_device import tau_mat_torch
from gnco_1m.fused.spectral_device_jax import mat2d_shape
from gnco_1m.fused.torch_step_math import _device_supports_fp64, torch

__all__ = [
    "StochasticTorchState",
    "polar_express_remez3_fast_torch",
    "remez3_schedule_py",
    "stochastic_torch_step",
]


@dataclass
class StochasticTorchState:
    """Per-parameter on-device stochastic state with cached tau_mat & Remez-3 schedule."""

    m: Any
    v: Any | None = None
    step: int = 0
    is_coupled_2d: bool | None = None
    tau_m: float = 0.0
    use_bf16: bool = False
    remez_coeffs: tuple[tuple[float, float], ...] | None = None


def remez3_schedule_py(
    p: int, tau_noise: float = 0.1, k_iters: int = 4, u: float = 1.1920929e-7, safety: float = 1.0,
) -> tuple[tuple[float, float], ...]:
    """Precomputes exact algebraic Degree-3 Remez Polar-Express (a_k, b_k) in pure Python (0 syncs)."""
    tn = max(0.0, min(1.0, float(tau_noise)))
    l0 = min(max(math.sqrt(u), tn / math.sqrt(float(max(p, 1)))), 1.0 - u)
    lk, uk = l0, float(safety)
    out: list[tuple[float, float]] = []
    for _ in range(k_iters):
        s2 = lk * lk + lk * uk + uk * uk
        xs = math.sqrt(s2 / 3.0)
        dk = (2.0 / 3.0) * xs + (lk * uk * (lk + uk)) / s2
        ak, bk = 2.0 / dk, -2.0 / (dk * s2)
        out.append((ak, bk))
        lk, uk = ak * lk + bk * (lk**3), ak * xs + bk * (xs**3)
    return tuple(out)


def polar_express_remez3_fast_torch(
    mat_2d: Any, coeffs: tuple[tuple[float, float], ...], u: float, use_bf16: bool = False,
) -> Any:
    """Zero-sync 4-iter cubic Remez Polar-Express (8 GEMMs, NaN/Inf/overflow-isolated)."""
    assert torch is not None
    r, c = mat_2d.shape
    tr = r > c
    m = mat_2d.T if tr else mat_2d
    max_abs = m.abs().max()
    fin_m = torch.isfinite(max_abs) & (max_abs > u)
    x_s = torch.where(fin_m, m / torch.where(fin_m, max_abs, torch.ones_like(max_abs)), torch.zeros_like(m))
    nrm_s = torch.linalg.vector_norm(x_s)
    valid = fin_m & torch.isfinite(nrm_s) & (nrm_s > u)
    den = torch.where(valid, nrm_s, torch.ones_like(nrm_s)) * (1.01 if use_bf16 else 1.0)
    x = torch.where(valid, x_s, torch.zeros_like(m)) / den
    if use_bf16:
        x = x.to(torch.bfloat16)
    for ak, bk in coeffs:
        y = x @ x.T
        x = torch.addmm(x, y, x, beta=ak, alpha=bk)
    return x.T if tr else x


def stochastic_torch_step(
    param: Any, grad: Any, p_state: dict[str, Any], lr: float = 2e-2, weight_decay: float = 0.0,
    numel_override: int | None = None,
) -> float:
    """Updates param in-place with 0 GPU syncs on 31/32 steps (cached tau_mat + fast Remez-3)."""
    assert torch is not None, "PyTorch is not installed"
    dev = param.device
    work_dt = (
        torch.float64
        if (param.dtype == torch.float64 and _device_supports_fp64(dev))
        else torch.float32
    )
    if "stoch_state" not in p_state:
        p_state["stoch_state"] = StochasticTorchState(m=torch.zeros(param.shape, device=dev, dtype=work_dt))
    st: StochasticTorchState = p_state["stoch_state"]
    st.step += 1
    u = float(torch.finfo(work_dt).eps)
    g = torch.nan_to_num(grad.detach().to(work_dt), nan=0.0, posinf=0.0, neginf=0.0)
    dims = mat2d_shape(tuple(param.shape))

    with torch.no_grad():
        if dims is not None:
            r, c = dims
            if st.is_coupled_2d is None or (st.step % 32 == 0):
                st.tau_m = tau_mat_torch((g + 0.95 * st.m).reshape(r, c), u)
                st.is_coupled_2d = st.tau_m > 0.1
            if st.is_coupled_2d:
                if st.remez_coeffs is None:
                    can_bf16 = param.is_cuda and param.dtype != torch.float64 and torch.cuda.is_bf16_supported()
                    st.use_bf16 = bool(can_bf16)
                    st.remez_coeffs = remez3_schedule_py(
                        min(r, c), tau_noise=0.1, k_iters=4, u=u, safety=(1.01 if st.use_bf16 else 1.0),
                    )
                st.m.mul_(0.95).add_(g)
                u_2d = g.add(st.m, alpha=0.95).reshape(r, c)
                q_2d = polar_express_remez3_fast_torch(u_2d, st.remez_coeffs, u=u, use_bf16=st.use_bf16)
                if weight_decay > 0.0:
                    param.mul_(1.0 - lr * weight_decay)
                scale_2d = lr * math.sqrt(max(1.0, float(r) / float(c)))
                q_out = q_2d.reshape(param.shape)
                param.add_(q_out if q_out.dtype == param.dtype else q_out.to(param.dtype), alpha=-scale_2d)
                p_state["last_tau_mat"] = st.tau_m
                return st.tau_m

        if st.v is None:
            st.v = torch.zeros_like(st.m)
        beta1, beta2 = 0.9, 0.99
        st.m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        st.v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        m_hat = st.m / (1.0 - beta1**st.step)
        v_hat = st.v / (1.0 - beta2**st.step)
        lr_1d = lr / (1.0 + math.log(max(numel_override or param.numel(), 2)))
        if weight_decay > 0.0:
            param.mul_(1.0 - lr_1d * weight_decay)
        upd = torch.nan_to_num(m_hat / (v_hat.sqrt() + 1e-8), nan=0.0, posinf=0.0, neginf=0.0)
        param.add_(upd.to(param.dtype), alpha=-lr_1d)
        p_state["last_tau_mat"] = st.tau_m
        return st.tau_m
