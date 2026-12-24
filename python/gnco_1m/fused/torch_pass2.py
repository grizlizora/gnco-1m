"""On-device PyTorch Pass-2 conformal WallState/Raydan ZH update & Philox BF16 SR."""

from __future__ import annotations

import math
from typing import Any

from gnco_1m.fused.torch_control import apply_compact_torch, cat_sel
from gnco_1m.fused.torch_step_math import (
    FusedTorchState,
    compact_m_torch,
    philox_bf16_sr_add,
    rel_scale_f,
    torch,
)
from gnco_1m.fused.wall_math import wall_eff_radius_f, wall_on_accept_f


def torch_pass2_update(
    param: Any, x: Any, g: Any, loss_val: float, st: FusedTorchState,
    us_p: Any, uy_p: Any, us_g: Any, uy_g: Any, us_gp: Any, uy_gp: Any,
    x_n: float, g_n: float, s_sq: float, lam_pre: float, cos_sy: float,
    coh_ct: float, tau_glass: float, tau_saddle: float, l_t: float, cubic_alpha: float,
    pi_3: float, w_k: float, grad_coh: bool, kappa: float, u: float, seed: int,
) -> tuple[Any, bool]:
    """Executes Pass-2 conformal step, WallState c_speed, Raydan/ZH ledger & BF16 SR."""
    assert torch is not None
    work_dt, dev, d = st.p.dtype, st.p.device, x.numel()
    eta_noise = max(math.sqrt(st.eta * max(x_n, 1.0) / max(g_n, u)), st.eta)
    eta_eff = (eta_noise if (not grad_coh and g_n > u) else st.eta) if st.count == 0 else st.alpha_pre
    dt_s = math.sqrt(max(eta_eff, u))
    r_glob = max(x_n, 1.0) * 2.0
    s_norm = math.sqrt(max(s_sq, 0.0)) if st.step > 0 else 0.0
    is_stoch = (st.count == 0) and (not grad_coh)
    r_eff = (
        r_glob if is_stoch
        else wall_eff_radius_f(st.wall_tau_g, st.wall_l, st.wall_r_cap, r_glob, s_norm, g_n, l_t, u)
    )
    c_spd = r_eff / max(dt_s, u)
    m_eff = max(math.ceil(math.log2(d + 2)), 2.0)
    smooth_kick = (st.count > 0) and (tau_saddle == 0.0) and (st.wall_tau_g < 0.5 / m_eff)
    if smooth_kick:
        hd, cp, cg = 1.0, 0.0, -dt_s
    else:
        damp_arg = ((1.0 - tau_saddle) + 0.5 * (1.0 - coh_ct) + 0.25 * pi_3) * math.sqrt(max(lam_pre, 0.0)) * dt_s
        hd = 1.0 if st.step == 0 else math.exp(-damp_arg)
        cp, cg = hd * kappa, -dt_s
    m_cur, _, ord_c = compact_m_torch(st, u)
    p_mid = cp * st.p + cg * g
    if ord_c:
        up_m = cp * cat_sel(us_p, uy_p, ord_c, dev) + cg * cat_sel(us_g, uy_g, ord_c, dev)
        bp = apply_compact_torch(st, p_mid, up_m, m_cur, ord_c)
    else:
        bp = st.gamma_0 * p_mid
    q_m, v_m = max(float(torch.dot(p_mid, bp)), 0.0), float(torch.dot(bp, bp))
    step_v = (dt_s / math.sqrt(1.0 + v_m / max(c_spd * c_spd, u * u))) * bp
    q_e, v_e = q_m * hd * hd, v_m * hd * hd
    k_e = q_e / (math.sqrt(1.0 + v_e / max(c_spd * c_spd, u * u)) + 1.0)
    loss_fin = math.isfinite(loss_val)
    if loss_fin and loss_val < st.f_ref:
        st.last_energy += st.f_ref - loss_val
        st.f_ref, u_pot = loss_val, 0.0
    elif loss_fin:
        u_pot = max(loss_val - st.f_ref, 0.0)
    else:
        u_pot = float("inf")
    gam_zh = (1.0 - 1.0 / m_eff) if tau_glass <= u else (1.0 - 1.0 / m_eff) * (1.0 - 0.5 * (1.0 + cos_sy) * w_k)
    rolled_back = False
    if loss_fin and u_pot + k_e <= st.last_energy:
        q_new = gam_zh * st.zh_q + 1.0
        st.last_energy = (gam_zh * st.zh_q * st.last_energy + u_pot + k_e) / q_new
        st.zh_q, st.reservoir_b, beta_sh = q_new, max(st.last_energy - (u_pot + k_e), 0.0), 1.0
        st.wall_r_cap = wall_on_accept_f(st.wall_r_cap, r_glob)
    elif loss_fin and u_pot <= st.last_energy:
        st.reservoir_b = 0.0
        beta_sh = max(0.0, min(1.0, rel_scale_f(max(st.last_energy - u_pot, 0.0), q_e, v_e, c_spd, u)))
        st.wall_r_cap = wall_on_accept_f(st.wall_r_cap, r_glob)
    else:
        omega = max((u_pot - st.last_energy) / max(st.last_energy, u), 0.0) if loss_fin else 1.0
        brake = (1.0 / (1.0 + omega)) if is_stoch else (1.0 / (1.0 + math.log1p(omega)))
        is_wall = (tau_glass >= 0.5) or (tau_glass > math.sqrt(u) and omega > 1.0)
        st.eta, st.reservoir_b, beta_sh = st.eta * brake, 0.0, 0.0
        if is_wall or is_stoch:
            st.alpha_pre = max(st.alpha_pre * brake, u)
        if st.step > 0:
            if (not is_stoch) and (not is_wall):
                step_v = cubic_alpha * st.s_prev
            else:
                s_lim = max(0.5 * s_norm, u) if is_stoch else max(min(brake, 0.5) * s_norm, u)
                if not is_stoch:
                    st.wall_r_cap = s_lim
                if ord_c:
                    bg_p = apply_compact_torch(st, st.g_prev, cat_sel(us_gp, uy_gp, ord_c, dev), m_cur, ord_c)
                else:
                    bg_p = st.gamma_0 * st.g_prev
                bt_eta = st.eta if st.count == 0 else st.alpha_pre
                sc = bt_eta * min(s_lim / max(bt_eta * float(torch.linalg.norm(bg_p)), u), 1.0)
                step_v = -sc * bg_p
            rolled_back = True
        else:
            step_v = step_v * brake
    with torch.no_grad():
        delta_x = (step_v - st.s_prev) if rolled_back else step_v
        if param.dtype == torch.bfloat16:
            x_bf16, s_act = philox_bf16_sr_add(param.detach().reshape(-1), delta_x, st.step, seed)
            param.copy_(x_bf16.reshape(param.shape))
        else:
            x_old_f = x.clone()
            param.add_(delta_x.to(param.dtype).reshape(param.shape))
            s_act = param.detach().reshape(-1).to(work_dt) - x_old_f
    st.p.copy_(torch.zeros_like(st.p) if beta_sh == 0.0 else (hd * beta_sh) * p_mid)
    st.s_prev2.copy_(st.s_prev)
    if not rolled_back:
        if st.step > 0:
            st.sf_count += 1
            st.x_sf_avg.add_((x - st.x_sf_avg) / float(st.sf_count))
        st.s_prev.copy_(s_act)
        st.g_prev.copy_(g)
        st.f_prev = loss_val
    else:
        st.s_prev.copy_(s_act + st.s_prev)
    st.step += 1
    st.steps_since_escape += 1
    return s_act, (st.steps_since_escape >= st.k_min_escape)
