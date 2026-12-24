"""Genuine 3-kernel CUDA Triton deterministic fused step (guarded for K12 macOS/CPU/MPS parity)."""

import importlib.util
from typing import Any

from gnco_1m.fused.quant_guards import nan_fmax_amax
from gnco_1m.fused.triton_gram import triton_control_and_u_comb
from gnco_1m.fused.triton_helpers import triton_bf16_pass2
from gnco_1m.fused.triton_ref import _two_stage_reduce_ref, triton_scalar_control

__all__ = ["HAS_TRITON", "_two_stage_reduce_ref", "nan_fmax_amax", "triton_fused_step", "triton_scalar_control"]

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_TRITON_PKG = importlib.util.find_spec("triton") is not None
HAS_TRITON: bool = False
if _HAS_TORCH and _HAS_TRITON_PKG:
    import torch
    import triton
    import triton.language as tl
    HAS_TRITON = bool(torch.cuda.is_available())

    @triton.jit  # type: ignore[untyped-decorator]
    def pass1_reduce_kernel(x_ptr, g_ptr, gp_ptr, s_ptr, p_ptr, out_partials, n_elements, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
        """Deterministic Stage-1 per-CTA partial reductions (10 slots, zero tl.atomic_add)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gpv = tl.load(gp_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        pv = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        yv, base = gv - gpv, pid * 10
        tl.store(out_partials + base + 0, tl.sum(xv * xv, axis=0))
        tl.store(out_partials + base + 1, tl.sum(gv * gv, axis=0))
        tl.store(out_partials + base + 2, tl.sum(gpv * gpv, axis=0))
        tl.store(out_partials + base + 3, tl.sum(sv * sv, axis=0))
        tl.store(out_partials + base + 4, tl.sum(yv * yv, axis=0))
        tl.store(out_partials + base + 5, tl.sum(sv * yv, axis=0))
        tl.store(out_partials + base + 6, tl.sum(gv * gpv, axis=0))
        tl.store(out_partials + base + 7, tl.sum(pv * pv, axis=0))
        tl.store(out_partials + base + 8, tl.sum(pv * gv, axis=0))
        tl.store(out_partials + base + 9, tl.sum(sv * gpv, axis=0))

    @triton.jit  # type: ignore[untyped-decorator]
    def control_1cta_kernel(partials_ptr, scalars_ptr, num_blocks, BLOCK_R: tl.constexpr):  # type: ignore[no-untyped-def]
        """Deterministic Stage-2 chunked 1-CTA reduction supporting arbitrary d up to 10^9."""
        for slot in tl.static_range(10):
            acc = 0.0
            for offset in range(0, num_blocks, BLOCK_R):
                offs = offset + tl.arange(0, BLOCK_R)
                vals = tl.load(partials_ptr + offs * 10 + slot, mask=offs < num_blocks, other=0.0)
                acc = acc + tl.sum(vals, axis=0)
            tl.store(scalars_ptr + slot, acc)

    @triton.jit  # type: ignore[untyped-decorator]
    def pass2_update_kernel(  # type: ignore[no-untyped-def]
        x_ptr, p_ptr, g_ptr, gp_ptr, s_ptr, s2_ptr, x_avg_ptr, u_comb_ptr, dx_out_ptr,
        cp, cg, gamma_0, step_scale, p_damp, sf_inv, rollback, n_elements,
        BLOCK: tl.constexpr, HAS_U_COMB: tl.constexpr, WRITE_DX: tl.constexpr,
    ):
        """Fused Pass-2 zero-copy in-place CUDA update (compile-time HAS_U_COMB & WRITE_DX)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        pv = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gpv = tl.load(gp_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        is_rb = rollback != 0
        p_mid = tl.where(is_rb, cg * gpv, cp * pv + cg * gv)
        if HAS_U_COMB:
            step = step_scale * (gamma_0 * p_mid + tl.load(u_comb_ptr + offs, mask=mask, other=0.0).to(tl.float32))
        else:
            step = step_scale * (gamma_0 * p_mid)
        dx = tl.where(is_rb, step - sv, step)
        x_new = xv + dx
        tl.store(x_ptr + offs, x_new, mask=mask)
        tl.store(p_ptr + offs, p_damp * p_mid, mask=mask)
        tl.store(s2_ptr + offs, sv, mask=mask)
        x_avg = tl.load(x_avg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_avg_ptr + offs, tl.where(is_rb, x_avg, x_avg + sf_inv * (x_new - x_avg)), mask=mask)
        tl.store(gp_ptr + offs, tl.where(is_rb, gpv, gv), mask=mask)
        tl.store(s_ptr + offs, step, mask=mask)
        if WRITE_DX:
            tl.store(dx_out_ptr + offs, dx, mask=mask)


def triton_fused_step(
    param: Any, grad: Any, loss_val: float, st: Any, seed: int = 42, return_dx: bool = True,
) -> tuple[Any, bool]:
    """Executes zero-copy in-place 3-kernel CUDA Triton path (cached scratch + constexpr Pass 2)."""
    if not HAS_TRITON:
        raise RuntimeError("triton_fused_step requires CUDA + Triton (HAS_TRITON=False)")
    n, block = param.numel(), 1024
    if n == 0:
        return (torch.empty_like(param.detach().reshape(-1)) if return_dx else None), False
    if param.dtype == torch.float64 or st.p.dtype != torch.float32:
        from gnco_1m.fused.torch_kernel import torch_fused_step
        dx_t, due = torch_fused_step(param, grad, loss_val, st, seed=seed)
        return (dx_t if return_dx else None), due
    num_blocks = (n + block - 1) // block
    if st._tri_partials is None or st._tri_partials.shape[0] != num_blocks:
        st._tri_partials = torch.empty((num_blocks, 10), device=param.device, dtype=torch.float32)
    st._tri_scalars = st._tri_scalars if st._tri_scalars is not None else torch.empty(10, device=param.device)
    fp32_ip = (param.dtype == torch.float32) and bool(param.is_contiguous())
    g_ip = (grad.dtype == torch.float32) and bool(grad.is_contiguous())
    x_f = param.detach().view(-1) if fp32_ip else param.detach().reshape(-1).to(torch.float32)
    g_f = grad.detach().view(-1) if g_ip else grad.detach().reshape(-1).to(torch.float32)
    pass1_reduce_kernel[(num_blocks,)](x_f, g_f, st.g_prev, st.s_prev, st.p, st._tri_partials, n, BLOCK=block)
    control_1cta_kernel[(1,)](st._tri_partials, st._tri_scalars, num_blocks, BLOCK_R=1024)
    u, s_list = float(torch.finfo(torch.float32).eps), [float(v) for v in st._tri_scalars.tolist()]
    cp, cg, step_sc, p_damp, rb, u_comb = triton_control_and_u_comb(s_list, loss_val, st, g_f, n, u)
    if param.dtype == torch.bfloat16:
        dx_act = triton_bf16_pass2(param, x_f, g_f, loss_val, st, cp, cg, step_sc, p_damp, rb, u_comb, seed)
    else:
        x_buf, dx_act = (x_f if fp32_ip else x_f.clone()), (torch.empty_like(x_f) if return_dx else None)
        with torch.no_grad():
            pass2_update_kernel[(num_blocks,)](
                x_buf, st.p, g_f, st.g_prev, st.s_prev, st.s_prev2, st.x_sf_avg,
                u_comb if u_comb is not None else x_buf, dx_act if return_dx else x_buf,
                cp, cg, st.gamma_0, step_sc, p_damp, 1.0 / float(st.step + 2), int(rb), n,
                BLOCK=block, HAS_U_COMB=(u_comb is not None), WRITE_DX=return_dx,
            )
            if not fp32_ip:
                param.copy_(x_buf.to(param.dtype).reshape(param.shape))
        st.f_prev = st.f_prev if rb else loss_val
    st.step, st.steps_since_escape = st.step + 1, st.steps_since_escape + 1
    return (dx_act if return_dx else None), (st.steps_since_escape >= st.k_min_escape)
