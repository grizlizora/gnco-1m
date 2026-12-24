"""PyTorch Gram-diversity eviction & Zhou-Gao-Dai ABB SignedSecant push helper."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.torch_step_math import FusedTorchState, torch


def push_gram_torch(
    st: FusedTorchState, y: Any, g: Any, s_sq: float, y_sq: float, sy: float, cos_sy: float,
    us_s: Any, uy_s: Any, us_y: Any, uy_y: Any, us_p: Any, uy_p: Any,
    us_g: Any, uy_g: Any, us_gp: Any, uy_gp: Any, tau_glass: float, u: float,
) -> bool:
    """Rank-1 on-device SignedSecant push with Gram-diversity eviction and Zhou-Gao-Dai ABB."""
    assert torch is not None
    u2, tau_c = u * u, max(0.0, min(1.0, tau_glass))
    if not (s_sq > u2 and y_sq > u2 and abs(cos_sy) > tau_c and (cos_sy > math.sqrt(u) or (-cos_sy) > u**0.25)):
        return False
    pos, lam_s = cos_sy > math.sqrt(u), sy / s_sq
    a_y = 1.0 if pos else cos_sy * cos_sy
    a_s = 0.0 if pos else ((1.0 - cos_sy * cos_sy) * abs(lam_s) - 2.0 * cos_sy * cos_sy * lam_s)
    sig_t = sy if pos else abs(sy)
    yt_sq = a_s * a_s * s_sq + 2.0 * a_s * a_y * sy + a_y * a_y * y_sq
    if yt_sq <= u2 or sig_t <= u * math.sqrt(s_sq * yt_sq):
        return False
    if st.count >= st.max_rank:
        if tau_c <= math.sqrt(u) and len(st.order) > 1:
            s_n, best_pos, best_c = math.sqrt(s_sq), 0, -1.0
            for pos_i in range(len(st.order) - 1):
                slot_k = st.order[pos_i]
                sk_n = math.sqrt(max(float(st.g_ss[slot_k, slot_k]), 0.0))
                col = abs(float(us_s[slot_k])) / (sk_n * s_n + u)
                if col > best_c:
                    best_c, best_pos = col, pos_i
            sl = st.order.pop(best_pos)
        else:
            sl = st.order.pop(0)
        st.order.append(sl)
    else:
        sl = st.count
        st.order.append(sl)
    st.s_buf[sl].copy_(st.s_prev)
    st.y_buf[sl].copy_(a_s * st.s_prev + a_y * y)
    ss_c, sy_c = us_s.clone(), (a_s * us_s + a_y * us_y).clone()
    ys_c, yy_c = uy_s.clone(), (a_s * uy_s + a_y * uy_y).clone()
    ss_c[sl], sy_c[sl], ys_c[sl], yy_c[sl] = s_sq, sig_t, sig_t, yt_sq
    st.g_ss[:, sl], st.g_ss[sl, :] = ss_c, ss_c
    st.g_sy[:, sl], st.g_sy[sl, :] = sy_c, ys_c
    st.g_yy[:, sl], st.g_yy[sl, :] = yy_c, yy_c
    st.valid_mask[sl], st.head, st.count = 1.0, (sl + 1) % st.max_rank, min(st.count + 1, st.max_rank)
    g_bb1, g_bb2 = max(s_sq / sig_t, u), max(sig_t / yt_sq, u)
    if tau_c <= math.sqrt(u) and cos_sy * cos_sy >= 0.5:
        st.gamma_0 = g_bb1
    elif tau_c <= math.sqrt(u):
        st.gamma_0 = g_bb2
    else:
        w_c = 0.5 * cos_sy * cos_sy * (1.0 - tau_c)
        st.gamma_0 = max(math.exp(w_c * math.log(g_bb1) + (1.0 - w_c) * math.log(g_bb2)), u)
    us_p[sl], uy_p[sl] = torch.dot(st.s_prev, st.p), torch.dot(st.y_buf[sl], st.p)
    us_g[sl], uy_g[sl] = torch.dot(st.s_prev, g), torch.dot(st.y_buf[sl], g)
    us_gp[sl], uy_gp[sl] = torch.dot(st.s_prev, st.g_prev), torch.dot(st.y_buf[sl], st.g_prev)
    return True
