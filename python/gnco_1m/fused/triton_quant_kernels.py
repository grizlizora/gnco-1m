"""Triton @triton.jit kernels for INT8 / sqrt(v)-UINT8 fused state updates with FTZ & deadband."""

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

__all__ = ["HAS_TRITON", "triton_q_nesterov_2d_kernel", "triton_q_rms_1d_kernel"]

triton_q_nesterov_2d_kernel = None
triton_q_rms_1d_kernel = None

if HAS_TRITON:
    @triton.jit  # type: ignore[untyped-decorator]
    def _q_nesterov_2d_kernel(  # type: ignore[no-untyped-def]
        g_ptr, qm_ptr, sm_ptr, u_ptr, n_elem, c1_init, k0_init, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        s_old = tl.load(sm_ptr + pid)
        qm = tl.load(qm_ptr + offs, mask=mask, other=0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = 0.95 * (qm * (s_old * (1.0 / 127.0))) + g
        m = tl.where(tl.abs(m) < 1.17549435e-38, 0.0, m)
        tl.store(u_ptr + offs, g + 0.95 * m, mask=mask)
        m_clean = tl.where(mask & (m == m), tl.minimum(tl.maximum(m, -1e30), 1e30), 0.0)
        s_new = tl.max(tl.abs(m_clean), axis=0)
        valid = s_new > 1.17549435e-38
        keep_old = valid & (s_old > 0.0) & (s_new <= s_old) & ((s_old - s_new) <= 0.01 * s_old)
        s_use = tl.where(keep_old, s_old, s_new)
        inv_s = tl.where(valid, 127.0 / tl.where(valid, s_use, 1.0), 0.0)
        c0 = offs.to(tl.int64) & 0xFFFFFFFF
        c1 = tl.full([BLOCK], c1_init, tl.int64) & 0xFFFFFFFF
        k0 = tl.full([BLOCK], k0_init, tl.int64) & 0xFFFFFFFF
        for _ in tl.static_range(4):
            prod = c0 * 0x5BD1E995
            c0 = (((prod >> 32) & 0xFFFFFFFF) ^ c1 ^ k0) & 0xFFFFFFFF
            c1 = prod & 0xFFFFFFFF
            k0 = (k0 + 0x7F4A7C15) & 0xFFFFFFFF
        u24 = (c0 & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        sc = tl.minimum(tl.maximum(m_clean * inv_s, -127.0), 127.0) + u24
        q_i = tl.minimum(tl.maximum(tl.floor(sc).to(tl.int32), -127), 127).to(tl.int8)
        tl.store(qm_ptr + offs, tl.where(mask, q_i, 0).to(tl.int8))
        tl.store(sm_ptr + pid, tl.where(valid, s_use, 0.0), mask=~keep_old)

    @triton.jit  # type: ignore[untyped-decorator]
    def _q_rms_1d_kernel(  # type: ignore[no-untyped-def]
        p_ptr, g_ptr, qm_ptr, sm_ptr, qv_ptr, sv_ptr, n_elem, c1m_init, c1v_init, k0_init,
        lr_1d, wd_scale, bc1, sqrt_bc2, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        qm = tl.load(qm_ptr + offs, mask=mask, other=0).to(tl.float32)
        qv = tl.load(qv_ptr + offs, mask=mask, other=0).to(tl.float32)
        sm, sv = tl.load(sm_ptr + pid), tl.load(sv_ptr + pid)
        m = 0.9 * (qm * (sm * (1.0 / 127.0))) + 0.1 * g
        m = tl.where(tl.abs(m) < 1.17549435e-38, 0.0, m)
        r_old = qv * (sv * (1.0 / 255.0))
        v = 0.99 * (r_old * r_old) + 0.01 * g * g
        v = tl.where(tl.abs(v) < 1.17549435e-38, 0.0, v)
        upd = (m * (sqrt_bc2 / bc1)) / (tl.sqrt(tl.maximum(v, 0.0)) + 1e-8 * sqrt_bc2)
        tl.store(p_ptr + offs, p * wd_scale - lr_1d * upd, mask=mask)
        m_c = tl.where(mask & (m == m), tl.minimum(tl.maximum(m, -1e30), 1e30), 0.0)
        r_c = tl.sqrt(tl.where(mask & (v == v), tl.minimum(tl.maximum(v, 0.0), 1e30), 0.0))
        sm_n, sv_n = tl.max(tl.abs(m_c), axis=0), tl.max(r_c, axis=0)
        vm, vv = sm_n > 1.17549435e-38, sv_n > 1.17549435e-38
        keep_m = vm & (sm > 0.0) & (sm_n <= sm) & ((sm - sm_n) <= 0.01 * sm)
        keep_v = vv & (sv > 0.0) & (sv_n <= sv) & ((sv - sv_n) <= 0.01 * sv)
        sm_use, sv_use = tl.where(keep_m, sm, sm_n), tl.where(keep_v, sv, sv_n)
        invm = tl.where(vm, 127.0 / tl.where(vm, sm_use, 1.0), 0.0)
        invv = tl.where(vv, 255.0 / tl.where(vv, sv_use, 1.0), 0.0)
        cm = offs.to(tl.int64) & 0xFFFFFFFF
        cv = cm
        c1m = tl.full([BLOCK], c1m_init, tl.int64) & 0xFFFFFFFF
        c1v = tl.full([BLOCK], c1v_init, tl.int64) & 0xFFFFFFFF
        km = tl.full([BLOCK], k0_init, tl.int64) & 0xFFFFFFFF
        kv = km
        for _ in tl.static_range(4):
            pm, pv = cm * 0x5BD1E995, cv * 0x5BD1E995
            cm = (((pm >> 32) & 0xFFFFFFFF) ^ c1m ^ km) & 0xFFFFFFFF
            cv = (((pv >> 32) & 0xFFFFFFFF) ^ c1v ^ kv) & 0xFFFFFFFF
            c1m, c1v = pm & 0xFFFFFFFF, pv & 0xFFFFFFFF
            km, kv = (km + 0x7F4A7C15) & 0xFFFFFFFF, (kv + 0x7F4A7C15) & 0xFFFFFFFF
        um = (cm & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        uv = (cv & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        sc_m = tl.minimum(tl.maximum(m_c * invm, -127.0), 127.0) + um
        qm_n = tl.minimum(tl.maximum(tl.floor(sc_m).to(tl.int32), -127), 127)
        sc_v = tl.minimum(tl.maximum(r_c * invv, 0.0), 255.0) + uv
        qv_n = tl.minimum(tl.maximum(tl.floor(sc_v).to(tl.int32), 0), 255)
        tl.store(qm_ptr + offs, tl.where(mask, qm_n, 0).to(tl.int8))
        tl.store(qv_ptr + offs, tl.where(mask, qv_n, 0).to(tl.uint8))
        tl.store(sm_ptr + pid, tl.where(vm, sm_use, 0.0), mask=~keep_m)
        tl.store(sv_ptr + pid, tl.where(vv, sv_use, 0.0), mask=~keep_v)

    triton_q_nesterov_2d_kernel = _q_nesterov_2d_kernel
    triton_q_rms_1d_kernel = _q_rms_1d_kernel
