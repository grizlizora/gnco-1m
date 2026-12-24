"""Pure-device 2D tau_mat & Degree-3 Remez (Polar-Express) spectral blending for PyTorch & JAX."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.spectral_device_jax import (
    apply_2d_spectral_blend_jax,
    mat2d_shape,
    polar_express_remez3_jax,
    tau_mat_jax,
)
from gnco_1m.fused.torch_step_math import philox_bf16_sr_add, rel_scale_f, torch

__all__ = [
    "apply_2d_spectral_blend_jax",
    "apply_2d_spectral_blend_torch",
    "polar_express_remez3_jax",
    "polar_express_remez3_torch",
    "tau_mat_jax",
    "tau_mat_torch",
]


def tau_mat_torch(mat_2d: Any, u: float) -> float:
    """Zero-magic 2D matrix structure detector tau_mat on device (single .item() sync)."""
    assert torch is not None
    r, c = mat_2d.shape
    if r < 2 or c < 2:
        return 0.0
    m = mat_2d if r <= c else mat_2d.T
    pf = float(m.shape[0])
    max_abs = m.abs().max()
    ms = m / torch.clamp(max_abs, min=u)
    a0 = ms @ ms.T
    diag = torch.diagonal(a0)
    tr_a, tr_a2, diag_sq = diag.sum(), (a0 * a0).sum(), (diag * diag).sum()
    valid = (
        torch.isfinite(max_abs) & (max_abs > u)
        & torch.isfinite(tr_a) & torch.isfinite(tr_a2)
        & (tr_a > u) & (tr_a2 > u)
    )
    tr_a_s, tr_a2_s = torch.clamp(tr_a, min=u), torch.clamp(tr_a2, min=u)
    phi_rank = torch.clamp((pf / (pf - 1.0)) * (1.0 - tr_a2_s / (tr_a_s * tr_a_s)), 0.0, 1.0)
    phi_aniso = torch.sqrt(torch.clamp(1.0 - (tr_a_s * tr_a_s) / (pf * tr_a2_s), min=0.0))
    phi_coup = torch.sqrt(torch.clamp(1.0 - diag_sq / tr_a2_s, min=0.0))
    raw = torch.clamp((phi_rank * phi_aniso * phi_coup) ** (1.0 / 3.0), 0.0, 1.0)
    return float(torch.where(valid, raw, torch.zeros_like(raw)).item())


def polar_express_remez3_torch(mat_2d: Any, tau_noise: float, u: float) -> tuple[Any, Any]:
    """Pure-device PyTorch Degree-3 Remez Polar-Express returning (Q_b, M_op SPD) on mat.device."""
    assert torch is not None
    r, c = mat_2d.shape
    tr = r > c
    m = mat_2d.T if tr else mat_2d
    p = m.shape[0]
    max_abs = float(m.abs().max())
    if not math.isfinite(max_abs) or max_abs <= u:
        return torch.zeros_like(mat_2d), torch.zeros((p, p), device=m.device, dtype=m.dtype)
    ms = m / max_abs
    a0 = ms @ ms.T
    tr_a, tr_a2 = float(torch.diagonal(a0).sum()), float((a0 * a0).sum())
    sig_bar = max(min(math.sqrt(max(tr_a, u)), tr_a2**0.25), u)
    l0 = min(max(math.sqrt(u), max(0.0, min(1.0, tau_noise)) / math.sqrt(float(p))), 1.0 - u)
    eye = torch.eye(p, device=m.device, dtype=m.dtype)
    xk, rk = ms / sig_bar, l0 * eye
    lk, uk = l0, math.sqrt(1.0 + l0 * l0)
    tol = max(math.sqrt(u), 0.5 * max(0.0, min(1.0, tau_noise)))
    k_max = max(1, math.ceil(math.log2(1.0 / l0)) + math.ceil(math.log2(-math.log2(u))))
    for _ in range(k_max):
        yk = (xk @ xk.T) + (rk @ rk.T)
        if math.sqrt(float(((yk - eye) ** 2).sum()) / float(p)) <= tol or (uk - lk) <= u:
            break
        s2 = lk * lk + lk * uk + uk * uk
        xs = math.sqrt(s2 / 3.0)
        dk = (2.0 / 3.0) * xs + (lk * uk * (lk + uk)) / s2
        ak, bk = 2.0 / dk, -2.0 / (dk * s2)
        ck = ak * eye + bk * yk
        xk = ck @ xk
        rk = ck @ rk
        lk, uk = ak * lk + bk * (lk**3), ak * xs + bk * (xs**3)
    m_sc = 0.5 * (rk + rk.T) / max(l0 * sig_bar, u)
    return (xk.T if tr else xk), m_sc / max_abs


def apply_2d_spectral_blend_torch(
    param: Any, s_act: Any, st: Any, shape: tuple[int, ...], seed: int = 42
) -> float:
    """Applies pure-device 2D Remez-3 spectral blend + exact relativistic transport to param."""
    assert torch is not None
    dims = mat2d_shape(shape)
    if dims is None:
        return 0.0
    r, c = dims
    work_dt = st.p.dtype
    u = float(torch.finfo(work_dt).eps)
    p_ref_f = st.p if float(torch.dot(st.p, st.p)) > u else st.g_prev
    p_ref = p_ref_f.reshape(r, c)
    tau_m = tau_mat_torch(p_ref, u)
    if tau_m <= u:
        return tau_m
    qb, m_op = polar_express_remez3_torch(p_ref, 0.0, u)
    p_s, q_s = float(min(r, c)), float(max(r, c))
    alpha_b = math.sqrt(p_s / q_s) * (
        float((p_ref * p_ref).sum()) / (max(float((p_ref * qb).sum()), 0.0) + u)
    )
    step_2d = s_act.reshape(r, c)
    sp = (m_op @ step_2d.T).T if r > c else (m_op @ step_2d)
    delta_corr = ((0.5 * tau_m) * (alpha_b * sp - step_2d)).reshape(-1)
    x_n = float(torch.linalg.norm(param.detach().reshape(-1).to(work_dt)))
    c_spd = (max(x_n, 1.0) * 2.0) / math.sqrt(max(st.eta if st.count == 0 else st.alpha_pre, u))
    q_old, v_old = max(float(torch.dot(p_ref_f, s_act)), 0.0), float(torch.dot(s_act, s_act))
    k_old = q_old / (math.sqrt(1.0 + v_old / max(c_spd * c_spd, u * u)) + 1.0)
    s_hyb = s_act + delta_corr
    q_new, v_new = max(float(torch.dot(p_ref_f, s_hyb)), 0.0), float(torch.dot(s_hyb, s_hyb))
    kap_norm = min(1.0, math.sqrt(v_old / max(v_new, u)))
    kappa = rel_scale_f(k_old, q_new, v_new, c_spd, u) if (k_old > u and q_new > u) else kap_norm
    corr_final = (kappa * s_hyb) - s_act
    with torch.no_grad():
        if param.dtype == torch.bfloat16:
            x_bf, c_act = philox_bf16_sr_add(param.detach().reshape(-1), corr_final, st.step + 1, seed)
            param.copy_(x_bf.reshape(param.shape))
            st.s_prev.add_(c_act)
        else:
            param.add_(corr_final.to(param.dtype).reshape(param.shape))
            st.s_prev.add_(corr_final)
    return tau_m
