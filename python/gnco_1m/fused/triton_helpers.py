"""Triton helpers: low-rank compact-Gram u_comb and BF16 stochastic-rounding Pass-2."""

from __future__ import annotations

from typing import Any


def triton_u_comb(st: Any, g_f: Any, cp: float, cg: float, rb: int, u: float) -> Any:
    """Computes low-rank compact Gram correction U M (U^T p_mid) on CUDA; None when count==0."""
    from gnco_1m.fused.torch_step_math import compact_m_torch, torch

    assert torch is not None
    m_cur, _, ord_c = compact_m_torch(st, u)
    if not ord_c:
        return None
    idx, r = torch.tensor(ord_c, device=g_f.device, dtype=torch.long), len(ord_c)
    s_sel, y_sel = st.s_buf.index_select(0, idx), st.y_buf.index_select(0, idx)
    if rb:
        u_vec = cg * torch.cat([s_sel @ st.g_prev, y_sel @ st.g_prev])
    else:
        u_vec = cp * torch.cat([s_sel @ st.p, y_sel @ st.p]) + cg * torch.cat([s_sel @ g_f, y_sel @ g_f])
    z = m_cur @ u_vec
    return (z[:r] @ s_sel) + (z[r:] @ y_sel)


def triton_bf16_pass2(
    param: Any, x_f: Any, g_f: Any, loss_val: float, st: Any,
    cp: float, cg: float, step_sc: float, p_damp: float, rb: int, u_comb: Any, seed: int,
) -> Any:
    """Executes BF16 Philox stochastic-rounding Pass-2 update on device and returns dx_act."""
    from gnco_1m.fused.torch_step_math import philox_bf16_sr_add, torch

    assert torch is not None
    p_mid = (cg * st.g_prev) if rb else (cp * st.p + cg * g_f)
    bp = (st.gamma_0 * p_mid + u_comb) if u_comb is not None else (st.gamma_0 * p_mid)
    step_fp32 = step_sc * bp
    dx_in = (step_fp32 - st.s_prev) if rb else step_fp32
    x_bf, dx_act = philox_bf16_sr_add(param.detach().reshape(-1), dx_in, st.step, seed)
    with torch.no_grad():
        param.copy_(x_bf.reshape(param.shape))
    st.s_prev2.copy_(st.s_prev)
    st.s_prev.copy_((dx_act + st.s_prev) if rb else dx_act)
    st.p.copy_(p_damp * p_mid)
    if not rb:
        st.g_prev.copy_(g_f)
        st.f_prev = loss_val
        st.x_sf_avg.add_((x_f + dx_act - st.x_sf_avg) / float(st.step + 2))
    return dx_act
