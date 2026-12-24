//! Zero-copy C ABI reverse-communication interface for GNCO-1M (C/C++/Fortran/Julia/OpenMM/PETSc).

use core::slice;

use gnco_core::engine::{CoreAblation, CoreEngine};
use gnco_core::{validate_finite_slice, validate_pair};

pub struct GncoHandle { engine: CoreEngine, out_buf: Vec<f64> }

#[repr(C)]
pub struct GncoDiagnostics {
    pub rayleigh_lambda: f64,
    pub chaos_chi: f64,
    pub frenet_coherence: f64,
    pub energy_ledger: f64,
    pub tau_glass: f64,
    pub credit_balance: f64,
    pub phase_weights: [f64; 5],
    pub basin_reset: i32,
    pub escape_authorized: i32,
    pub ledger_accepted: i32,
}

/// Creates a stateful O(d) GNCO-1M reverse-communication handle. Returns NULL on invalid input.
/// # Safety
/// `x0_ptr` must be valid for reads of `dim` finite `f64` elements when non-null.
#[no_mangle]
pub unsafe extern "C" fn gnco_create(
    x0_ptr: *const f64, dim: usize, eps_ovh: f64, mantissa_bits: u32,
) -> *mut GncoHandle {
    if x0_ptr.is_null() || dim == 0 || !eps_ovh.is_finite() || eps_ovh < 0.0 { return core::ptr::null_mut(); }
    let xs = unsafe { slice::from_raw_parts(x0_ptr, dim) };
    if validate_finite_slice(xs).is_err() { return core::ptr::null_mut(); }
    let bits = if mantissa_bits == 0 { 53 } else { mantissa_bits };
    Box::into_raw(Box::new(GncoHandle {
        engine: CoreEngine::new(xs.to_vec(), eps_ovh, bits, CoreAblation::default()),
        out_buf: vec![0.0_f64; dim],
    }))
}

/// Copies the current query vector x into `x_out`. Returns 0 on success.
/// # Safety
/// `handle` must come from `gnco_create` and `x_out` be writable for `dim` doubles.
#[no_mangle]
pub unsafe extern "C" fn gnco_ask(handle: *const GncoHandle, x_out: *mut f64, dim: usize) -> i32 {
    if handle.is_null() || x_out.is_null() { return -1; }
    let h = unsafe { &*handle };
    if dim != h.engine.x.len() { return -2; }
    unsafe { slice::from_raw_parts_mut(x_out, dim) }.copy_from_slice(&h.engine.x);
    0
}

/// Submits (f_val, grad) and advances one O(d) step. Returns 0 on success.
/// # Safety
/// `handle` must be valid, `grad_ptr` readable for `dim` doubles, `diag_out` nullable or valid.
#[no_mangle]
pub unsafe extern "C" fn gnco_tell(
    handle: *mut GncoHandle, f_val: f64, grad_ptr: *const f64, dim: usize, diag_out: *mut GncoDiagnostics,
) -> i32 {
    if handle.is_null() || grad_ptr.is_null() || !f_val.is_finite() { return -1; }
    let h = unsafe { &mut *handle };
    if dim != h.engine.x.len() { return -2; }
    let grad = unsafe { slice::from_raw_parts(grad_ptr, dim) };
    if validate_finite_slice(grad).is_err() { return -3; }
    let out = h.engine.tell_and_step_into(f_val, grad, 2, &mut h.out_buf);
    if !diag_out.is_null() {
        unsafe {
            *diag_out = GncoDiagnostics {
                rayleigh_lambda: out.rayleigh_lambda, chaos_chi: out.chaos_chi,
                frenet_coherence: out.frenet_coherence, energy_ledger: out.energy_ledger,
                tau_glass: out.tau_glass, credit_balance: out.credit_balance,
                phase_weights: out.phase_weights, basin_reset: i32::from(out.basin_reset),
                escape_authorized: i32::from(out.escape_authorized),
                ledger_accepted: i32::from(out.ledger_accepted),
            };
        }
    }
    0
}

/// Injects an accepted non-local escape point and resets Schedule-Free / secant history.
/// # Safety
/// `handle` must be valid and `x_new_ptr` readable for `dim` finite doubles.
#[no_mangle]
pub unsafe extern "C" fn gnco_accept_escape(
    handle: *mut GncoHandle, x_new_ptr: *const f64, dim: usize, f_new: f64,
) -> i32 {
    if handle.is_null() || x_new_ptr.is_null() || !f_new.is_finite() { return -1; }
    let h = unsafe { &mut *handle };
    if dim != h.engine.x.len() { return -2; }
    let xn = unsafe { slice::from_raw_parts(x_new_ptr, dim) };
    if validate_finite_slice(xn).is_err() { return -3; }
    h.engine.accept_escape(xn, f_new);
    0
}

/// Returns exact live allocated O(d) scalar footprint across CoreEngine + ChaosFilter.
/// # Safety
/// `handle` must be null or a valid pointer from `gnco_create`.
#[no_mangle]
pub unsafe extern "C" fn gnco_memory_scalars(handle: *const GncoHandle) -> usize {
    if handle.is_null() { 0 } else { unsafe { &*handle }.engine.memory_scalars() }
}

/// Frees a handle allocated by `gnco_create`.
/// # Safety
/// `handle` must be null or a pointer from `gnco_create` not previously freed.
#[no_mangle]
pub unsafe extern "C" fn gnco_free(handle: *mut GncoHandle) {
    if !handle.is_null() { drop(unsafe { Box::from_raw(handle) }); }
}

/// Pairwise + Neumaier sum over `len` finite doubles (returns NaN on null/empty/non-finite).
/// # Safety
/// `ptr` must be valid for reads of `len` contiguous `f64` elements when non-null.
#[no_mangle]
pub unsafe extern "C" fn gnco_pairwise_sum(ptr: *const f64, len: usize) -> f64 {
    if ptr.is_null() || len == 0 { return f64::NAN; }
    let xs = unsafe { slice::from_raw_parts(ptr, len) };
    if validate_finite_slice(xs).is_err() { return f64::NAN; }
    gnco_core::numerics::pairwise_sum(xs)
}

/// Pairwise dot product over two arrays of `len` finite doubles (returns NaN on invalid input).
/// # Safety
/// `a` and `b` must each be valid for reads of `len` contiguous `f64` elements when non-null.
#[no_mangle]
pub unsafe extern "C" fn gnco_pairwise_dot(a: *const f64, b: *const f64, len: usize) -> f64 {
    if a.is_null() || b.is_null() || len == 0 { return f64::NAN; }
    let sa = unsafe { slice::from_raw_parts(a, len) };
    let sb = unsafe { slice::from_raw_parts(b, len) };
    if validate_pair(sa, sb).is_err() { return f64::NAN; }
    gnco_core::numerics::pairwise_dot(sa, sb)
}
