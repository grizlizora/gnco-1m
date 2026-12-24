//! PyO3 zero-copy bindings for Chaos Filter (Gap 5), Energy Ledger (Gap 6) & Spectral Block ().

use gnco_core::{
    chaos_filter::{ChaosFilter, DeadbeatParams},
    energy_ledger::{covariant_metric_transport, master_energy, relativistic_scale_factor, wfr_chemical_dissipation, EnergyLedgerController, LedgerSnapshot},
    spectral_block::{matrix_structure_tau, polar_express_remez3},
    validate_finite_slice, validate_pair,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use crate::puzzles_ctrl::slice_1d;

type DeadbeatOut<'py> = (Bound<'py, PyArray1<f64>>, bool, bool, f64);
type ConformalOut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, f64, f64);
type PolarOut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, usize);

#[pyfunction]
pub fn py_relativistic_scale_factor(k_target: f64, q: f64, v: f64, c_speed: f64) -> PyResult<f64> {
    if ![k_target, q, v, c_speed].iter().all(|x| x.is_finite()) { return Err(PyValueError::new_err("scalars must be finite")); }
    Ok(relativistic_scale_factor(k_target, q, v, c_speed))
}
#[pyfunction]
pub fn py_matrix_structure_tau(block: PyReadonlyArray1<'_, f64>, rows: usize, cols: usize, mantissa_bits: u32) -> PyResult<f64> {
    let s = slice_1d(&block)?;
    let expected = rows.checked_mul(cols).ok_or_else(|| PyValueError::new_err("rows * cols overflow"))?;
    if s.len() != expected { return Err(PyValueError::new_err("block length != rows * cols")); }
    Ok(matrix_structure_tau(s, rows, cols, mantissa_bits))
}
#[pyfunction]
pub fn py_polar_express_remez3<'py>(
    py: Python<'py>, block: PyReadonlyArray1<'_, f64>, rows: usize, cols: usize, tau_noise: f64, mantissa_bits: u32,
) -> PyResult<PolarOut<'py>> {
    if !tau_noise.is_finite() { return Err(PyValueError::new_err("tau_noise must be finite")); }
    let s = slice_1d(&block)?;
    let expected = rows.checked_mul(cols).ok_or_else(|| PyValueError::new_err("rows * cols overflow"))?;
    if s.len() != expected { return Err(PyValueError::new_err("block length != rows * cols")); }
    let (q, m, it) = polar_express_remez3(s, rows, cols, tau_noise, mantissa_bits);
    Ok((q.into_pyarray(py), m.into_pyarray(py), it))
}

#[pyclass]
pub struct PyChaosFilter { inner: ChaosFilter, dim: usize }

#[pymethods]
impl PyChaosFilter {
    #[new]
    fn new(dim: usize, max_window: usize) -> Self { Self { inner: ChaosFilter::new(dim, max_window), dim } }
    fn update_frenet(&mut self, step: PyReadonlyArray1<'_, f64>, mantissa_bits: u32) -> PyResult<(f64, f64)> {
        let s = slice_1d(&step)?;
        if s.len() != self.dim { return Err(PyValueError::new_err(format!("step length {} != dim {}", s.len(), self.dim))); }
        Ok(self.inner.update_frenet(s, mantissa_bits))
    }

    #[pyo3(signature = (step, mode_dir, eta, lambda_i, frenet_tau, w_k, mantissa_bits, x_norm=None))]
    #[allow(clippy::too_many_arguments)]
    fn apply_deadbeat<'py>(
        &self, py: Python<'py>, step: PyReadonlyArray1<'_, f64>, mode_dir: PyReadonlyArray1<'_, f64>,
        eta: f64, lambda_i: f64, frenet_tau: f64, w_k: f64, mantissa_bits: u32, x_norm: Option<f64>,
    ) -> PyResult<DeadbeatOut<'py>> {
        let xn = x_norm.unwrap_or(1.0);
        if ![eta, lambda_i, frenet_tau, w_k, xn].iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err("apply_deadbeat scalars must be finite"));
        }
        let (st, md) = (slice_1d(&step)?, slice_1d(&mode_dir)?);
        validate_pair(st, md).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut s = st.to_vec();
        let v = self.inner.apply_deadbeat(&mut s, md, DeadbeatParams { eta, lambda_i, frenet_tau, w_k, x_norm: xn, mantissa_bits });
        Ok((s.into_pyarray(py), v.is_escape_mode, v.deadbeat_applied, v.deadbeat_scale))
    }
}

#[pyclass]
pub struct PyEnergyLedger { inner: EnergyLedgerController }

#[pymethods]
impl PyEnergyLedger {
    #[new]
    fn new(initial_reservoir: f64, initial_f: f64) -> PyResult<Self> {
        if !initial_reservoir.is_finite() || !initial_f.is_finite() { return Err(PyValueError::new_err("initial scalars must be finite")); }
        Ok(Self { inner: EnergyLedgerController::new(initial_reservoir, initial_f) })
    }
    fn shifted_potential(&mut self, f_val: f64) -> PyResult<f64> {
        if !f_val.is_finite() { return Err(PyValueError::new_err("f_val must be finite")); }
        Ok(self.inner.shifted_potential(f_val))
    }
    #[pyo3(signature = (p, grad, dt, c_speed, proposed_deposit=0.0, xi_damp=None))]
    #[allow(clippy::too_many_arguments)]
    fn conformal_step<'py>(&mut self, py: Python<'py>, p: PyReadonlyArray1<'_, f64>, grad: PyReadonlyArray1<'_, f64>, dt: f64, c_speed: f64, proposed_deposit: f64, xi_damp: Option<f64>) -> PyResult<ConformalOut<'py>> {
        let xi = xi_damp.unwrap_or(self.inner.thermostat_xi);
        if ![dt, c_speed, proposed_deposit, xi].iter().all(|v| v.is_finite()) { return Err(PyValueError::new_err("conformal_step scalars must be finite")); }
        let (ps, gs) = (slice_1d(&p)?, slice_1d(&grad)?);
        validate_pair(ps, gs).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner.thermostat_xi = xi.max(0.0);
        let mut pv = ps.to_vec();
        let (step, kin, work) = self.inner.conformal_step(&mut pv, gs, dt, c_speed, proposed_deposit);
        Ok((step.into_pyarray(py), pv.into_pyarray(py), kin, work))
    }
    fn reconcile(&mut self, new_phys_energy: f64) -> PyResult<(f64, bool)> {
        if !new_phys_energy.is_finite() { return Err(PyValueError::new_err("new_phys_energy must be finite")); }
        Ok(self.inner.reconcile(new_phys_energy))
    }
    #[pyo3(signature = (u_pot, k_kin, p_metric_sq, c_speed, dim, cos_sy, w_k, v_sq=None))]
    #[allow(clippy::too_many_arguments)]
    fn reconcile_zhang_hager(
        &mut self, u_pot: f64, k_kin: f64, p_metric_sq: f64, c_speed: f64, dim: usize, cos_sy: f64, w_k: f64, v_sq: Option<f64>,
    ) -> PyResult<(f64, bool, f64, f64)> {
        let v = v_sq.unwrap_or(p_metric_sq);
        if ![u_pot, k_kin, p_metric_sq, c_speed, cos_sy, w_k, v].iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("reconcile_zhang_hager scalars must be finite"));
        }
        Ok(self.inner.reconcile_zhang_hager(u_pot, k_kin, p_metric_sq, v, c_speed, dim, cos_sy, w_k))
    }
    fn reservoir(&self) -> f64 { self.inner.reservoir_b }
    fn f_ref(&self) -> f64 { self.inner.f_ref }
    #[staticmethod]
    fn wfr_dissipation(energies: Vec<f64>, weights: Vec<f64>, tau_w: f64, kappa_w: f64) -> PyResult<f64> {
        if !tau_w.is_finite() || !kappa_w.is_finite() { return Err(PyValueError::new_err("tau_w and kappa_w must be finite")); }
        validate_pair(&energies, &weights).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(wfr_chemical_dissipation(&energies, &weights, tau_w, kappa_w))
    }
    #[staticmethod]
    fn transport_momentum<'py>(py: Python<'py>, p: Vec<f64>, g_old: Vec<f64>, g_new: Vec<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        validate_pair(&p, &g_old).map_err(|e| PyValueError::new_err(e.to_string()))?;
        validate_pair(&p, &g_new).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut pv = p; covariant_metric_transport(&mut pv, &g_old, &g_new);
        Ok(pv.into_pyarray(py))
    }
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn compute_master_energy(pot: f64, psi: f64, p_sq: f64, c: f64, q: f64, xi: f64, kl: f64, tw: f64, hom: f64, res: f64) -> PyResult<f64> {
        validate_finite_slice(&[pot, psi, p_sq, c, q, xi, kl, tw, hom, res]).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(master_energy(LedgerSnapshot { potential_excess: pot, memory_psi: psi, momentum_norm_sq: p_sq, c_speed: c, thermostat_mass_q: q, thermostat_xi: xi, kl_weight_div: kl, tau_w: tw, homotopy_energy: hom, reservoir_b: res }))
    }
}
