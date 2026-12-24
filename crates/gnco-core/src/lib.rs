//! GNCO-1M core native library: O(d)-memory deterministic non-convex optimization primitives.

pub mod autodetector;
pub mod budget_credit;
pub mod chaos_filter;
pub mod dual_cert;
pub mod energy_ledger;
pub mod energy_math;
pub mod engine;
pub mod engine_step;
pub mod engine_step_safe;
pub mod fiber_swarm;
pub mod gram_cache;
pub mod gram_exact;
pub mod nonnormal_guard;
pub mod numerics;
pub mod phase_switcher;
pub mod secant_thermo;
pub mod signed_secant;
pub mod spectral_block;
pub mod spectral_ops;
pub mod spectral_remez;
pub mod wfr_dpp;

/// Errors returned by boundary contract validators (K3, U5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractError {
    EmptyInput,
    LengthMismatch { expected: usize, actual: usize },
    NonFiniteValue { index: usize },
    InvalidParameter(&'static str),
}

impl core::fmt::Display for ContractError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "input vector must be non-empty"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteValue { index } => {
                write!(f, "non-finite value detected at index {index}")
            }
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
        }
    }
}

impl std::error::Error for ContractError {}

/// Validates that a slice is non-empty and contains only finite values.
pub fn validate_finite_slice(xs: &[f64]) -> Result<(), ContractError> {
    if xs.is_empty() {
        return Err(ContractError::EmptyInput);
    }
    for (index, &v) in xs.iter().enumerate() {
        if !v.is_finite() {
            return Err(ContractError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// Validates that two slices share the same non-zero length and are finite.
pub fn validate_pair(a: &[f64], b: &[f64]) -> Result<(), ContractError> {
    if a.is_empty() {
        return Err(ContractError::EmptyInput);
    }
    if a.len() != b.len() {
        return Err(ContractError::LengthMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    validate_finite_slice(a)?;
    validate_finite_slice(b)
}
