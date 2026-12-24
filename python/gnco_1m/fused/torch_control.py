"""On-device PyTorch Frenet/W_K, compact Gram application, and homeostasis helpers."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.torch_step_math import FusedTorchState, torch


def cat_sel(a: Any, b: Any, order: list[int], dev: Any) -> Any:
    """Selects ordered ring slots from (a, b) and concatenates into 2r-vector on device."""
    assert torch is not None
    idx = torch.tensor(order, device=dev, dtype=torch.long)
    return torch.cat([a.index_select(0, idx), b.index_select(0, idx)])


def apply_compact_torch(st: FusedTorchState, vec: Any, u_vec: Any, m_mat: Any, order: list[int]) -> Any:
    """Evaluates B_t vec = gamma_0 * vec + U M (U^T vec) on device."""
    assert torch is not None
    if not order:
        return st.gamma_0 * vec
    idx, z, r = torch.tensor(order, device=vec.device, dtype=torch.long), m_mat @ u_vec, len(order)
    return st.gamma_0 * vec + (z[:r] @ st.s_buf.index_select(0, idx)) + (z[r:] @ st.y_buf.index_select(0, idx))


def qv_torch(gamma_0: float, vec_sq: float, u_v: Any, m_mat: Any, g_u: Any, u: float) -> tuple[float, float]:
    """Returns (Q = <w, B w>, Cauchy-Schwarz-guarded V = ||B w||^2) from 2r-dim algebra."""
    assert torch is not None
    z = m_mat @ u_v
    uz = float(torch.dot(u_v, z))
    q = max(gamma_0 * vec_sq + uz, 0.0)
    v_raw = (gamma_0**2) * vec_sq + 2.0 * gamma_0 * uz + float(z @ g_u @ z)
    return q, max(v_raw, (q * q) / max(vec_sq, u) if vec_sq > u else 0.0, 0.0)


def frenet_wk_torch(st: FusedTorchState, s_sq: float, u: float) -> tuple[float, float]:
    """Exact ChaosFilter Frenet tau & W_K matching Rust CoreEngine bit-for-bit."""
    assert torch is not None
    sn = math.sqrt(max(s_sq, 0.0))
    if sn <= u * max(sn, 1.0):
        return 1.0, 1.0
    if st.win_steps >= 8:
        st.net_disp.zero_()
        st.path_len = 0.0
        st.win_steps = 0
    st.net_disp.add_(st.s_prev)
    st.path_len += sn
    st.win_steps += 1
    w_k = max(0.0, min(1.0, float(torch.linalg.norm(st.net_disp)) / max(st.path_len, u)))
    tk = st.s_prev / sn
    if st.step < 2:
        return 1.0, w_k
    s2n = float(torch.linalg.norm(st.s_prev2))
    if s2n <= u:
        return 1.0, w_k
    tp = st.s_prev2 / s2n
    c = max(-1.0, min(1.0, float(torch.dot(tp, tk))))
    n_raw = c * tk - tp
    nn = float(torch.linalg.norm(n_raw))
    if nn <= u * 64.0:
        return (1.0 if c >= 0.0 else -1.0), w_k
    nk = n_raw / nn
    if not st.has_n:
        st.n_prev.copy_(nk)
        st.has_n = True
        return 1.0, w_k
    if 1.0 + c <= u * 64.0:
        tau = -1.0
    else:
        a, b, d0 = float(torch.dot(tk, st.n_prev)), float(torch.dot(tp, nk)), float(torch.dot(st.n_prev, nk))
        tau = max(-1.0, min(1.0, d0 - (a * b) / (1.0 + c)))
    st.n_prev.copy_(nk)
    return tau, w_k


def homeostasis_scalar(
    st: FusedTorchState, x_n: float, g_n: float, s_sq: float, y_sq: float, sy: float,
    cos_sy: float, coh_ct: float, chi_pre: float, grad_coh: bool, tau_noise: float, u: float,
    secant_clean: bool = False, pushed: bool = False, tau_glass: float = 0.0,
    tau_fp: float = 0.0, tau_nc: float = 0.0,
) -> None:
    """In-place Anti-Freeze BB1/BB2 + asinh homeostasis on st.eta & st.alpha_pre."""
    eta_sc = max(math.sqrt(u), min(1.0 / math.sqrt(u), max(x_n, 1.0) / max(g_n, u)))
    eta_sf, eps_s = max(st.eta, u * eta_sc), u * max(x_n * x_n, 1.0)
    lt, lam_abs = math.sqrt(max(y_sq / max(s_sq, u), 0.0)), abs(sy) / max(s_sq, u)
    if s_sq <= eps_s and g_n * g_n > u:
        ln_n = math.log(eta_sf) + math.asinh(math.log(eta_sc / eta_sf))
    elif not grad_coh and not secant_clean and lam_abs > u:
        ln_n = math.log(eta_sf) + math.asinh(math.log(max(1.0 / lam_abs, u * eta_sc) / eta_sf))
    elif chi_pre < -1.0:
        ln_n = math.log(eta_sf) - 0.5 * (1.0 - coh_ct) * math.log(1.0 - chi_pre)
    elif lt > u:
        eta_bb = (1.0 / lt) * (max(cos_sy, math.sqrt(u)) ** (-coh_ct)) if sy > u else (1.0 / lt)
        neg_b = max(coh_ct, 0.0) if sy <= 0.0 else 0.0
        ln_n = math.log(eta_sf) + math.asinh(math.log(max(eta_bb, u * eta_sc) / eta_sf)) + neg_b
    else:
        ln_n = math.log(eta_sf)
    st.eta = max(u * eta_sc, min((1.0 / u) * eta_sc, math.exp(ln_n)))
    ap_s = max(u, min(1.0 / math.sqrt(u), st.alpha_pre))
    exp_ap = tau_noise * math.cbrt(max(tau_glass, tau_fp, tau_nc)) if secant_clean else tau_noise
    ap_tgt = 1.0 if st.count == 0 else max((max(st.eta, u) / max(st.gamma_0, u)) ** exp_ap, 1.0)
    if pushed and secant_clean:
        st.alpha_pre = ap_tgt
    else:
        if chi_pre < -1.0:
            ap_ln = math.log(ap_s) - 0.5 * (1.0 - coh_ct) * math.log(1.0 - chi_pre)
        else:
            ap_ln = math.log(ap_s) + math.asinh(math.log(ap_tgt / ap_s))
        st.alpha_pre = max(u, min(ap_tgt, math.exp(ap_ln)))


def schmitt_p4_torch(st: FusedTorchState, chi_pre: float, frenet: float, u: float) -> float:
    """Exact Landau-cusp Schmitt gate for P4_chaos matching Rust PhaseSwitcher bit-for-bit."""
    y = -(chi_pre + 1.0) * max(-frenet, u) if (frenet <= 0.0 and chi_pre < -1.0) else -1.0
    st.p4_cnt += 1
    delta = y - st.p4_mean
    st.p4_mean += delta / float(st.p4_cnt)
    st.p4_m2 += delta * (y - st.p4_mean)
    sig = math.sqrt(st.p4_m2 / float(st.p4_cnt - 1)) if st.p4_cnt > 1 else 0.0
    h = y / sig if sig > u else (2.0 if y > 0.0 else (-2.0 if y < 0.0 else 0.0))
    c = 0.3849001794597505 * h
    if abs(h) < 1.0:
        th = math.acos(max(-1.0, min(1.0, h))) / 3.0
        sc = 2.0 / math.sqrt(3.0)
        rp, rn = sc * math.cos(th), sc * math.cos(th + math.tau / 3.0)
        st.p4_q = rp if abs(rp - st.p4_q) <= abs(rn - st.p4_q) else rn
    else:
        disc = math.sqrt(max(0.25 * c * c - 1.0 / 27.0, 0.0))
        st.p4_q = math.cbrt(0.5 * c + disc) + math.cbrt(0.5 * c - disc)
    return max(0.0, min(1.0, 0.5 * (st.p4_q + 1.0)))
