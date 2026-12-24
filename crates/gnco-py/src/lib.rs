//! PyO3 native extension for GNCO-1M with zero-copy NumPy PyArray1 returns.

mod engine;
mod puzzles_ctrl;
mod puzzles_energy;
mod puzzles_escape;
mod puzzles_nonnormal;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn pairwise_sum(xs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let slice = xs.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    gnco_core::validate_finite_slice(slice).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(gnco_core::numerics::pairwise_sum(slice))
}

#[pyfunction]
fn pairwise_dot(a: PyReadonlyArray1<'_, f64>, b: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let sa = a.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    let sb = b.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    gnco_core::validate_pair(sa, sb).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(gnco_core::numerics::pairwise_dot(sa, sb))
}

#[pyfunction]
fn stochastic_round_bf16_vec<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let slice = xs.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    gnco_core::validate_finite_slice(slice).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut rng = seed;
    let out: Vec<f32> = slice.iter().map(|&v| gnco_core::numerics::stochastic_round_bf16(v, &mut rng)).collect();
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn pairwise_l2_norm(xs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let slice = xs.as_slice().map_err(|e| PyValueError::new_err(format!("contiguous f64 required: {e}")))?;
    gnco_core::validate_finite_slice(slice).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(gnco_core::numerics::pairwise_l2_norm(slice))
}

#[pyfunction]
fn u_mach_for_bits(mantissa_bits: u32) -> f64 {
    gnco_core::numerics::u_mach_for_bits(mantissa_bits)
}

#[pymodule]
fn _gnco_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pairwise_sum, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_dot, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_l2_norm, m)?)?;
    m.add_function(wrap_pyfunction!(stochastic_round_bf16_vec, m)?)?;
    m.add_function(wrap_pyfunction!(u_mach_for_bits, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_ctrl::secant_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_ctrl::diagnose_spectrum, m)?)?;
    m.add_class::<puzzles_ctrl::PyCreditAccumulator>()?;
    m.add_class::<puzzles_ctrl::PyPhaseSwitcher>()?;
    m.add_class::<puzzles_energy::PyChaosFilter>()?;
    m.add_class::<puzzles_energy::PyEnergyLedger>()?;
    m.add_function(wrap_pyfunction!(puzzles_energy::py_relativistic_scale_factor, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_energy::py_matrix_structure_tau, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_energy::py_polar_express_remez3, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::wfr_solve_ess_beta, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::dpp_tangential_forces, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::wfr_anisotropic_sigma, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::wfr_orthogonal_respawn, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::gauge_dual_certificate, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::sdd_temple_kato_bound, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::tropical_charts_bound, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_escape::swarm_affine_merge, m)?)?;
    m.add_class::<puzzles_escape::PyFiberSwarm>()?;
    m.add_class::<engine::PyCoreEngine>()?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::py_power_of_two_exp, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::py_scale_pow2, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::gram_exact_eigh, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::py_precondition_gram_pow2, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::py_marchenko_pastur_knee_rank, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::py_eberlein_non_normality_3x3, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::ep3_guard_step, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::clifford_rotate_momentum, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::quintic_c2_switch, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::robust_mad_aci_step, m)?)?;
    m.add_function(wrap_pyfunction!(puzzles_nonnormal::py_secant_push_and_rank, m)?)?;
    Ok(())
}
