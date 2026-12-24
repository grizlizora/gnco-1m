//! PyO3 bindings for Secant Thermodynamics, Credit Accumulator, Phase Switcher, and Autodetector.

use gnco_core::{
    autodetector::{diagnose_landscape, route_puzzles},
    budget_credit::{ComputeTier, CreditAccumulator},
    phase_switcher::{PhaseObservables, PhaseSwitcher},
    secant_thermo::compute_secant_metrics,
    validate_finite_slice, validate_pair,
};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn slice_1d<'a>(arr: &'a PyReadonlyArray1<'a, f64>) -> PyResult<&'a [f64]> {
    let s = arr.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    validate_finite_slice(s).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(s)
}

type SecantTuple = (f64, f64, f64, f64, f64, f64, f64, f64);

#[pyfunction]
pub fn secant_metrics(
    s: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>,
    g_prev: PyReadonlyArray1<'_, f64>, g_curr: PyReadonlyArray1<'_, f64>,
    df: f64, eta: f64, mantissa_bits: u32,
) -> PyResult<SecantTuple> {
    if !df.is_finite() || !eta.is_finite() {
        return Err(PyValueError::new_err("df and eta must be finite"));
    }
    let (ss, sy, gp, gc) = (slice_1d(&s)?, slice_1d(&y)?, slice_1d(&g_prev)?, slice_1d(&g_curr)?);
    validate_pair(ss, sy).map_err(|e| PyValueError::new_err(e.to_string()))?;
    validate_pair(ss, gp).map_err(|e| PyValueError::new_err(e.to_string()))?;
    validate_pair(gp, gc).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let m = compute_secant_metrics(ss, sy, gp, gc, df, eta, mantissa_bits);
    Ok((
        m.rayleigh_lambda, m.eigen_defect_sq, m.chaos_chi, m.progress_rho,
        m.cubic_l3, m.rayleigh_cos, m.grad_align_cos, m.grad_ratio,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectrum(
    f_prev: f64, f_curr: f64, s: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>,
    g_prev: PyReadonlyArray1<'_, f64>, g_curr: PyReadonlyArray1<'_, f64>,
    eta: f64, frenet_tau: f64, block_frust: f64, mantissa_bits: u32,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if ![f_prev, f_curr, eta, frenet_tau, block_frust].iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("scalar inputs must be finite"));
    }
    let (ss, sy, gp, gc) = (slice_1d(&s)?, slice_1d(&y)?, slice_1d(&g_prev)?, slice_1d(&g_curr)?);
    validate_pair(ss, sy).map_err(|e| PyValueError::new_err(e.to_string()))?;
    validate_pair(ss, gp).map_err(|e| PyValueError::new_err(e.to_string()))?;
    validate_pair(gp, gc).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let m = compute_secant_metrics(ss, sy, gp, gc, f_curr - f_prev, eta, mantissa_bits);
    let spec = diagnose_landscape(f_prev, f_curr, ss, gp, gc, m, frenet_tau, block_frust, mantissa_bits);
    Ok((spec.tau.to_vec(), route_puzzles(spec, None).weights.to_vec()))
}

#[pyclass]
pub struct PyCreditAccumulator {
    inner: CreditAccumulator,
}

#[pymethods]
impl PyCreditAccumulator {
    #[new]
    fn new(eps_ovh: f64, b_max: f64) -> PyResult<Self> {
        if !eps_ovh.is_finite() || eps_ovh < 0.0 || !b_max.is_finite() || b_max < 0.0 {
            return Err(PyValueError::new_err("eps_ovh and b_max must be finite and non-negative"));
        }
        Ok(Self { inner: CreditAccumulator::new(eps_ovh, b_max) })
    }
    fn tick(&mut self) { self.inner.tick_base_step(); }
    fn try_spend(&mut self, cost: f64, tier: u8) -> PyResult<bool> {
        if !cost.is_finite() || cost < 0.0 {
            return Err(PyValueError::new_err("cost must be finite and non-negative"));
        }
        let t = match tier {
            1 => ComputeTier::Tier1CheapProbe,
            2 => ComputeTier::Tier2SubspaceEscape,
            3 => ComputeTier::Tier3GlobalLifting,
            _ => ComputeTier::Tier0ZeroCost,
        };
        Ok(self.inner.try_spend(cost, t))
    }
    fn debit_escape(&mut self, actual_evals: f64, f_before: f64, f_after: f64) -> PyResult<u8> {
        if !actual_evals.is_finite() || actual_evals < 0.0 || !f_before.is_finite() || !f_after.is_finite() {
            return Err(PyValueError::new_err("debit_escape scalars must be finite (actual_evals >= 0)"));
        }
        Ok(self.inner.debit_escape(actual_evals, f_before, f_after) as u8)
    }
    #[pyo3(signature = (hvp_cost=1))]
    fn min_tier_cost(&self, hvp_cost: usize) -> usize { self.inner.min_tier_cost(hvp_cost) }
    fn amortized_ratio(&self) -> f64 { self.inner.amortized_ratio() }
    fn balance(&self) -> f64 { self.inner.balance }
    fn current_tier(&self) -> u8 { self.inner.current_tier as u8 }
}

#[pyclass]
pub struct PyPhaseSwitcher {
    inner: PhaseSwitcher,
}

#[pymethods]
impl PyPhaseSwitcher {
    #[new]
    fn new() -> Self { Self { inner: PhaseSwitcher::default() } }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        chaos_chi: f64, frenet_coherence: f64, rayleigh_cos: f64, progress_rho: f64,
        grad_ratio: f64, ess_fraction: f64, swarm_size: usize, window_k: usize, loss: f64,
    ) -> PyResult<(Vec<f64>, bool)> {
        if ![chaos_chi, frenet_coherence, rayleigh_cos, progress_rho, grad_ratio, ess_fraction, loss]
            .iter().all(|v| v.is_finite())
        {
            return Err(PyValueError::new_err("PhaseSwitcher::step scalars must be finite"));
        }
        let obs = PhaseObservables {
            chaos_chi, frenet_coherence, rayleigh_cos, progress_rho,
            grad_ratio, ess_fraction, swarm_size, window_k,
        };
        let (pi, reset) = self.inner.step(obs, loss);
        Ok((pi.to_vec(), reset))
    }
}
