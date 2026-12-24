//! PyO3 zero-copy bindings for stateful CoreEngine (tell_and_step_into, escape_basis, last_routing).

use gnco_core::engine::{CoreAblation, CoreEngine};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::puzzles_ctrl::slice_1d;

type StepTuple<'py> = (
    Bound<'py, PyArray1<f64>>, f64, f64, f64, f64, bool,
    Vec<f64>, Vec<f64>, f64, f64, bool, bool,
);

type StepIntoTuple = (
    f64, f64, f64, f64, f64, bool, (f64, f64, f64, f64, f64), f64, f64, bool, bool,
);

#[pyclass]
pub struct PyCoreEngine {
    inner: CoreEngine,
}

#[pymethods]
impl PyCoreEngine {
    #[new]
    #[pyo3(signature = (x0, eps_ovh, mantissa_bits, chaos_filter, energy_ledger, phase_switcher, credit_amortizer, autodetector, block_shapes=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        x0: PyReadonlyArray1<'_, f64>, eps_ovh: f64, mantissa_bits: u32,
        chaos_filter: bool, energy_ledger: bool, phase_switcher: bool,
        credit_amortizer: bool, autodetector: bool, block_shapes: Option<Vec<(usize, usize)>>,
    ) -> PyResult<Self> {
        if !eps_ovh.is_finite() || eps_ovh < 0.0 {
            return Err(PyValueError::new_err("eps_ovh must be finite and non-negative"));
        }
        let xs = slice_1d(&x0)?.to_vec();
        let ablation = CoreAblation { chaos_filter, energy_ledger, phase_switcher, credit_amortizer, autodetector };
        let inner = CoreEngine::try_new_with_blocks(xs, eps_ovh, mantissa_bits, ablation, block_shapes.unwrap_or_default())
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (f_val, grad, hvp_cost=None))]
    fn tell_and_step<'py>(
        &mut self, py: Python<'py>, f_val: f64, grad: PyReadonlyArray1<'_, f64>, hvp_cost: Option<usize>,
    ) -> PyResult<StepTuple<'py>> {
        if !f_val.is_finite() { return Err(PyValueError::new_err("f_val must be finite")); }
        let g = slice_1d(&grad)?;
        if g.len() != self.inner.x.len() { return Err(PyValueError::new_err("grad length mismatch")); }
        let out = self.inner.tell_and_step_hvp(f_val, g, hvp_cost.unwrap_or(1));
        Ok((
            out.x_next.into_pyarray(py), out.rayleigh_lambda, out.chaos_chi, out.frenet_coherence,
            out.energy_ledger, out.ledger_accepted, out.phase_weights.to_vec(), out.routing_weights.to_vec(),
            out.tau_glass, out.credit_balance, out.basin_reset, out.escape_authorized,
        ))
    }

    /// Zero-copy step writing x_next directly into caller's pre-allocated `x_out` NumPy array.
    #[pyo3(signature = (f_val, grad, x_out, hvp_cost=None))]
    fn tell_and_step_into(
        &mut self, f_val: f64, grad: PyReadonlyArray1<'_, f64>,
        mut x_out: PyReadwriteArray1<'_, f64>, hvp_cost: Option<usize>,
    ) -> PyResult<StepIntoTuple> {
        if !f_val.is_finite() { return Err(PyValueError::new_err("f_val must be finite")); }
        let g = slice_1d(&grad)?;
        if g.len() != self.inner.x.len() { return Err(PyValueError::new_err("grad length mismatch")); }
        let out_slice = x_out.as_slice_mut().map_err(|_| PyValueError::new_err("x_out must be contiguous 1D f64"))?;
        if out_slice.len() != self.inner.x.len() { return Err(PyValueError::new_err("x_out length mismatch")); }
        let s = self.inner.tell_and_step_into(f_val, g, hvp_cost.unwrap_or(1), out_slice);
        let p = s.phase_weights;
        Ok((
            s.g_norm, s.rayleigh_lambda, s.chaos_chi, s.frenet_coherence, s.energy_ledger,
            s.ledger_accepted, (p[0], p[1], p[2], p[3], p[4]), s.tau_glass,
            s.credit_balance, s.basin_reset, s.escape_authorized,
        ))
    }

    /// Lazy Rust MGS orthonormal escape basis (call ONLY when escape_authorized == True).
    #[pyo3(signature = (max_rank=4))]
    fn escape_basis<'py>(&self, py: Python<'py>, max_rank: usize) -> Vec<Bound<'py, PyArray1<f64>>> {
        self.inner.escape_basis(max_rank).into_iter().map(|v| v.into_pyarray(py)).collect()
    }

    fn last_routing(&self) -> Vec<f64> { self.inner.last_routing.to_vec() }

    fn spectral_sam_perturbation<'py>(
        &self, py: Python<'py>, grad: PyReadonlyArray1<'_, f64>, dt: f64, c_speed: f64, tau_glass: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if ![dt, c_speed, tau_glass].iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err("spectral_sam scalars must be finite"));
        }
        let g = slice_1d(&grad)?;
        if g.len() != self.inner.x.len() { return Err(PyValueError::new_err("grad length mismatch")); }
        Ok(self.inner.spectral_sam_perturbation(g, dt, c_speed, tau_glass).into_pyarray(py))
    }

    fn accept_escape(&mut self, x_new: PyReadonlyArray1<'_, f64>, f_new: f64) -> PyResult<()> {
        let xn = slice_1d(&x_new)?;
        if xn.len() != self.inner.x.len() || !f_new.is_finite() {
            return Err(PyValueError::new_err("invalid escape point or loss"));
        }
        self.inner.accept_escape(xn, f_new);
        Ok(())
    }

    fn debit_escape(&mut self, actual_evals: f64, f_before: f64, f_after: f64) -> PyResult<u8> {
        if !actual_evals.is_finite() || actual_evals < 0.0 || !f_before.is_finite() || !f_after.is_finite() {
            return Err(PyValueError::new_err("debit_escape scalars must be finite (actual_evals >= 0)"));
        }
        Ok(self.inner.debit_escape(actual_evals, f_before, f_after))
    }

    fn max_escape_evals(&self) -> usize { self.inner.max_escape_evals() }
    fn amortized_ratio(&self) -> f64 { self.inner.amortized_ratio() }
    fn current_tier(&self) -> u8 { self.inner.current_tier() }

    fn set_swarm_ess(&mut self, ess_fraction: f64, swarm_size: usize) -> PyResult<()> {
        if !ess_fraction.is_finite() { return Err(PyValueError::new_err("ess_fraction must be finite")); }
        self.inner.set_swarm_ess(ess_fraction, swarm_size);
        Ok(())
    }

    fn current_x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> { self.inner.x.clone().into_pyarray(py) }
    fn schedule_free_avg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> { self.inner.x_sf_avg.clone().into_pyarray(py) }
    fn memory_scalars(&self) -> usize { self.inner.memory_scalars() }
}
