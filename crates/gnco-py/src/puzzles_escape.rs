//! PyO3 zero-copy bindings for Gap 1 (Dual Certificate), Gap 4 (WFR/DPP), and Gap 8 (Fiber Swarm).

use gnco_core::{
    dual_cert::{gauge_coupled_lower_bound, sdd_lower_eigenbound, temple_kato_lower, tropical_chart_lower_bound},
    fiber_swarm::{affine_hull_merge, FiberSwarm},
    wfr_dpp::{anisotropic_diffusion_sigma, orthogonal_wfr_respawn, solve_ess_beta, tangential_dpp_forces},
    validate_finite_slice, validate_pair,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::puzzles_ctrl::slice_1d;

/// Zero-copy extractor accepting list[np.ndarray] or list[list[float]] without .tolist() overhead.
fn extract_vecs(seq: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() { out.push(slice_1d(&arr)?.to_vec()); } else {
            let v: Vec<f64> = obj.extract()?;
            validate_finite_slice(&v).map_err(|e| PyValueError::new_err(e.to_string()))?;
            out.push(v);
        }
    }
    Ok(out)
}
#[pyfunction]
pub fn wfr_solve_ess_beta<'py>(py: Python<'py>, energies: Vec<f64>, normalized_entropy: f64) -> PyResult<(f64, Bound<'py, PyArray1<f64>>, f64)> {
    if !normalized_entropy.is_finite() { return Err(PyValueError::new_err("normalized_entropy must be finite")); }
    validate_finite_slice(&energies).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (beta, w, ess) = solve_ess_beta(&energies, normalized_entropy);
    Ok((beta, w.into_pyarray(py), ess))
}
#[pyfunction]
pub fn dpp_tangential_forces<'py>(py: Python<'py>, positions: &Bound<'_, PyAny>, weights: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pos = extract_vecs(positions)?;
    if pos.is_empty() || pos.len() != weights.len() { return Err(PyValueError::new_err("positions/weights mismatch")); }
    validate_finite_slice(&weights).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if pos.iter().any(|p| p.len() != pos[0].len()) { return Err(PyValueError::new_err("position dimension mismatch")); }
    PyArray2::from_vec2(py, &tangential_dpp_forces(&pos, &weights)).map_err(|e| PyValueError::new_err(e.to_string()))
}
#[pyfunction]
pub fn wfr_anisotropic_sigma(lambda_t: f64, normalized_entropy: f64) -> PyResult<f64> {
    if !lambda_t.is_finite() || !normalized_entropy.is_finite() { return Err(PyValueError::new_err("inputs must be finite")); }
    Ok(anisotropic_diffusion_sigma(lambda_t, normalized_entropy))
}
#[pyfunction]
pub fn wfr_orthogonal_respawn<'py>(py: Python<'py>, x_base: PyReadonlyArray1<'_, f64>, basis: &Bound<'_, PyAny>, radius: f64, seed: u64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if !radius.is_finite() { return Err(PyValueError::new_err("radius must be finite")); }
    let (xb, b_vecs) = (slice_1d(&x_base)?, extract_vecs(basis)?);
    for q in &b_vecs { validate_pair(xb, q).map_err(|e| PyValueError::new_err(e.to_string()))?; }
    Ok(orthogonal_wfr_respawn(xb, &b_vecs, radius, seed).into_pyarray(py))
}

#[pyfunction]
pub fn gauge_dual_certificate(
    quad_diag: PyReadonlyArray1<'_, f64>, linear_b: PyReadonlyArray1<'_, f64>,
    quartic_c: PyReadonlyArray1<'_, f64>, primal_value: f64, mantissa_bits: u32,
) -> PyResult<(f64, f64, f64, bool)> {
    if !primal_value.is_finite() { return Err(PyValueError::new_err("primal_value must be finite")); }
    let (a, b, c) = (slice_1d(&quad_diag)?, slice_1d(&linear_b)?, slice_1d(&quartic_c)?);
    validate_pair(a, b).map_err(|e| PyValueError::new_err(e.to_string()))?;
    validate_pair(a, c).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let out = gauge_coupled_lower_bound(a, b, c, primal_value, mantissa_bits);
    Ok((out.lower_bound, out.duality_gap, out.fp_margin, out.certified))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sdd_temple_kato_bound(
    diag: PyReadonlyArray1<'_, f64>, offdiag_sum: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray1<'_, f64>, lowrank_uv_norm: f64, rayleigh: f64, residual_sq: f64, gap_mu2: f64,
) -> PyResult<(f64, f64)> {
    if ![lowrank_uv_norm, rayleigh, residual_sq, gap_mu2].iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("spectral scalar inputs must be finite"));
    }
    let (ds, os, ws) = (slice_1d(&diag)?, slice_1d(&offdiag_sum)?, slice_1d(&weights)?);
    validate_pair(ds, os).map_err(|e| PyValueError::new_err(e.to_string()))?;
    validate_pair(ds, ws).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((sdd_lower_eigenbound(ds, os, ws, lowrank_uv_norm), temple_kato_lower(rayleigh, residual_sq, gap_mu2)))
}

#[pyfunction]
pub fn tropical_charts_bound(bounds: Vec<f64>) -> PyResult<f64> {
    validate_finite_slice(&bounds).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(tropical_chart_lower_bound(&bounds))
}

#[pyfunction]
pub fn swarm_affine_merge<'py>(
    py: Python<'py>, candidates: &Bound<'_, PyAny>, values: Vec<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cands = extract_vecs(candidates)?;
    if cands.is_empty() || cands.len() != values.len() {
        return Err(PyValueError::new_err("candidates and values must be non-empty and match"));
    }
    validate_finite_slice(&values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dim = cands[0].len();
    if cands.iter().any(|c| c.len() != dim) { return Err(PyValueError::new_err("candidate dimension mismatch")); }
    Ok(affine_hull_merge(&cands, &values).into_pyarray(py))
}

#[pyclass]
pub struct PyFiberSwarm { inner: FiberSwarm }

#[pymethods]
impl PyFiberSwarm {
    #[new]
    fn new(base: PyReadonlyArray1<'_, f64>, rank: usize, num_particles: usize, sigma_perp: f64, seed: u64) -> PyResult<Self> {
        if !sigma_perp.is_finite() { return Err(PyValueError::new_err("sigma_perp must be finite")); }
        Ok(Self { inner: FiberSwarm::new(slice_1d(&base)?.to_vec(), rank, num_particles, sigma_perp, seed) })
    }
    fn update_basis(&mut self, dir: PyReadonlyArray1<'_, f64>, max_rank: usize) -> PyResult<()> {
        let s = slice_1d(&dir)?;
        if s.len() != self.inner.base.len() { return Err(PyValueError::new_err("dir length != base dim")); }
        self.inner.update_basis(s, max_rank); Ok(())
    }
    fn materialize<'py>(&self, py: Python<'py>, idx: usize) -> Bound<'py, PyArray1<f64>> {
        self.inner.materialize_particle(idx).into_pyarray(py)
    }
    fn memory_scalars(&self) -> usize { self.inner.memory_scalars() }
    fn set_base(&mut self, base: PyReadonlyArray1<'_, f64>, sigma_perp: f64) -> PyResult<()> {
        if !sigma_perp.is_finite() { return Err(PyValueError::new_err("sigma_perp must be finite")); }
        let s = slice_1d(&base)?;
        if s.len() != self.inner.base.len() { return Err(PyValueError::new_err("base length != swarm dim")); }
        self.inner.base.copy_from_slice(s);
        self.inner.sigma_perp = sigma_perp.max(0.0);
        self.inner.step_index += 1; Ok(())
    }
}
