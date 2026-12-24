//! PyO3 bindings for exact stack Gram eigensolver, EP3 guard, Clifford rotor & MAD-ACI.

use gnco_core::gram_exact::{
    check_gram_full_rank, jacobi_eigh_sym, marchenko_pastur_knee_rank, power_of_two_exp,
    precondition_gram_pow2, scale_pow2,
};
use gnco_core::nonnormal_guard::{
    clifford_rotate_momentum as core_clifford, eberlein_non_normality_3x3 as core_eberlein,
    quintic_c2_switch as core_quintic, Ep3Guard, RobustMadAci,
};
use gnco_core::numerics::pairwise_dot;
use gnco_core::signed_secant::SignedSecantMetric;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn load_mat(slice: &[f64], m: usize) -> PyResult<[[f64; 8]; 8]> {
    if m == 0 || m > 8 || slice.len() != m * m {
        return Err(PyValueError::new_err("m must be in 1..=8 with g_flat.len() == m*m"));
    }
    gnco_core::validate_finite_slice(slice).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut mat = [[0.0_f64; 8]; 8];
    for (i, row) in mat.iter_mut().enumerate().take(m) {
        row[..m].copy_from_slice(&slice[i * m..(i + 1) * m]);
    }
    Ok(mat)
}

#[pyfunction]
pub fn py_power_of_two_exp(x: f64) -> i32 { power_of_two_exp(x) }

#[pyfunction]
pub fn py_scale_pow2(x: f64, exp: i32) -> f64 { scale_pow2(x, exp) }

type EighOut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, bool);

#[pyfunction]
pub fn gram_exact_eigh<'py>(py: Python<'py>, g_flat: PyReadonlyArray1<'_, f64>, m: usize) -> PyResult<EighOut<'py>> {
    let slice = g_flat.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    let mat = load_mat(slice, m)?;
    let full_rank = check_gram_full_rank(&mat, m, 1e-12);
    let (evals, evecs) = jacobi_eigh_sym(mat, m);
    let mut ev_flat = Vec::with_capacity(m * m);
    for row in evecs.iter().take(m) { ev_flat.extend_from_slice(&row[..m]); }
    Ok((evals[..m].to_vec().into_pyarray(py), ev_flat.into_pyarray(py), full_rank))
}

#[pyfunction]
pub fn py_precondition_gram_pow2<'py>(
    py: Python<'py>, g_flat: PyReadonlyArray1<'_, f64>, m: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Vec<i32>)> {
    let slice = g_flat.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    let mut mat = load_mat(slice, m)?;
    let exps = precondition_gram_pow2(&mut mat, m);
    let mut out = Vec::with_capacity(m * m);
    for row in mat.iter().take(m) { out.extend_from_slice(&row[..m]); }
    Ok((out.into_pyarray(py), exps[..m].to_vec()))
}

#[pyfunction]
pub fn py_marchenko_pastur_knee_rank(eigs_desc: Vec<f64>, dim: usize, n_samples: usize) -> usize {
    marchenko_pastur_knee_rank(&eigs_desc, dim, n_samples)
}

#[pyfunction]
pub fn py_eberlein_non_normality_3x3(a_flat: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let s = a_flat.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    if s.len() != 9 { return Err(PyValueError::new_err("expected 9 elements for 3x3 matrix")); }
    Ok(core_eberlein(&[[s[0], s[1], s[2]], [s[3], s[4], s[5]], [s[6], s[7], s[8]]]))
}

#[pyfunction]
pub fn ep3_guard_step(vectors: Vec<[f64; 3]>) -> f64 {
    let mut guard = Ep3Guard::new();
    let mut vol = 1.0_f64;
    for v in vectors { vol = guard.push_and_volume(v); }
    vol
}

#[pyfunction]
pub fn clifford_rotate_momentum<'py>(
    py: Python<'py>, p: PyReadonlyArray1<'_, f64>, neg_g: PyReadonlyArray1<'_, f64>, max_angle: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let sp = p.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    let sg = neg_g.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    gnco_core::validate_pair(sp, sg).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut out = sp.to_vec();
    let theta = core_clifford(&mut out, sg, max_angle);
    Ok((out.into_pyarray(py), theta))
}

#[pyfunction]
pub fn quintic_c2_switch(u: f64) -> f64 { core_quintic(u) }

#[pyfunction]
pub fn robust_mad_aci_step(scores: Vec<f64>, target_alpha: f64, gamma: f64) -> (f64, bool, f64, f64) {
    let mut aci = RobustMadAci::new(target_alpha, gamma);
    let mut last = (aci.alpha, false);
    for s in scores { last = aci.observe(s); }
    let (med, mad) = aci.mad_scale();
    (last.0, last.1, med, mad)
}

#[pyfunction]
#[allow(clippy::needless_range_loop)]
pub fn py_secant_push_and_rank(pairs: Vec<(Vec<f64>, Vec<f64>)>, max_rank: usize) -> (usize, bool) {
    let mut m = SignedSecantMetric::new(max_rank);
    for (s, y) in pairs { let _ = m.push(&s, &y, 53); }
    let k = m.s_buf.len();
    let mut g = [[0.0_f64; 8]; 8];
    for i in 0..k {
        for j in i..k {
            let d = pairwise_dot(&m.s_buf[i], &m.s_buf[j]);
            g[i][j] = d; g[j][i] = d;
        }
    }
    (k, check_gram_full_rank(&g, k, 1e-12))
}
