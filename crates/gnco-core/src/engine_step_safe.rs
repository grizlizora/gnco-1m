//! Zero-alloc safe step, local anharmonic WallState c_speed, log brake & dual-regime rollback.

use crate::chaos_filter::{ChaosFilter, DeadbeatParams};
use crate::energy_ledger::EnergyLedgerController;
use crate::energy_math::WallState;
use crate::engine_step::{CoreAblation, StepDiagnosticsRaw};
use crate::numerics::{pairwise_l2_norm, u_mach_for_bits};
use crate::signed_secant::SignedSecantMetric;
use crate::spectral_block::SpectralBlockMetric;

#[allow(clippy::too_many_arguments)]
pub fn compute_safe_step_into(
    x: &[f64], p: &mut [f64], grad: &[f64], g_prev: &[f64], s_prev: &[f64],
    eta: &mut f64, alpha_pre: &mut f64, f_val: f64, x_norm: f64, g_norm: f64,
    has_history: bool, diag: &StepDiagnosticsRaw, wall: &mut WallState,
    mantissa_bits: u32, ablation: CoreAblation, chaos: &ChaosFilter,
    ledger: &mut EnergyLedgerController, metric: &SignedSecantMetric,
    spectral: &mut SpectralBlockMetric, step_out: &mut [f64],
) -> (f64, bool, bool) {
    let u = u_mach_for_bits(mantissa_bits);
    let eta_eff = if metric.s_buf.is_empty() {
        if !diag.grad_coherent && g_norm > u { ((*eta) * (x_norm.max(1.0) / g_norm)).sqrt().max(*eta) } else { *eta }
    } else { *alpha_pre };
    let dt = eta_eff.max(u).sqrt();
    let r_glob = x_norm.max(1.0) * 2.0;
    let s_prev_norm = if has_history { pairwise_l2_norm(s_prev) } else { 0.0 };
    let is_stoch_noise = metric.s_buf.is_empty() && !diag.grad_coherent;
    let r_eff = if !is_stoch_noise {
        wall.effective_radius(r_glob, s_prev_norm, g_norm, diag.lipschitz_lt, u)
    } else {
        r_glob
    };
    let c_speed = r_eff / dt;

    let (kin, q_end, v_end) = if ablation.energy_ledger {
        // Pure relativistic L-BFGS kick on 1D smooth valleys (m_eff = ZH horizon, zero magic).
        let m_eff = ((x.len() + 2) as f64).log2().ceil().max(2.0);
        if !spectral.is_active() && !metric.s_buf.is_empty() && diag.tau_saddle == 0.0 && wall.tau_g_ema < 0.5 / m_eff {
            p.fill(0.0);
            ledger.thermostat_xi = 0.0;
        } else {
            let base_z = 1.0 - diag.tau_saddle;
            ledger.thermostat_xi = 2.0 * (base_z + 0.5 * (1.0 - diag.coh_ct) + 0.25 * diag.pi[3]) * diag.lam_pre.max(0.0).sqrt();
        }
        ledger.preconditioned_conformal_step_into(
            p, grad, |w, out| spectral.apply_into(metric, w, out), dt, c_speed, step_out,
        )
    } else {
        spectral.apply_into(metric, grad, step_out);
        for so in step_out.iter_mut() { *so *= -eta_eff; }
        (0.0, 0.0, 0.0)
    };

    // Gate deadbeat strictly on diag.chi < -1.0 (safe floor 0.25 inside ChaosFilter).
    if ablation.chaos_filter && has_history && diag.chi < -1.0 {
        let dp = DeadbeatParams { eta: eta_eff, lambda_i: diag.lam_pre, frenet_tau: diag.frenet, w_k: diag.w_k, x_norm, mantissa_bits };
        let _ = chaos.apply_deadbeat(step_out, s_prev, dp);
    }

    let u_pot = ledger.shifted_potential(f_val);
    let (e_closed, accepted, beta_shell, omega) = ledger.reconcile_zhang_hager_gated(
        u_pot, kin, q_end, v_end, c_speed, x.len(), diag.cos_sy, diag.w_k, diag.tau_glass,
    );
    let mut rolled_back = false;
    if ablation.energy_ledger {
        if !accepted {
            p.fill(0.0);
            let brake = if !is_stoch_noise { 1.0 / (1.0 + omega.ln_1p()) } else { 1.0 / (1.0 + omega) };
            let is_wall = diag.tau_glass >= 0.5 || (diag.tau_glass > u.sqrt() && omega > 1.0);
            *eta *= brake;
            if is_wall || is_stoch_noise { *alpha_pre = (*alpha_pre * brake).max(u); }
            if has_history {
                if !is_stoch_noise && !is_wall {
                    // Exact 0-eval Cubic Hermite rollback on smooth valleys.
                    for (so, &sp) in step_out.iter_mut().zip(s_prev.iter()) { *so = diag.cubic_alpha * sp; }
                } else {
                    // Dyadic r_cap (deterministic wall) or damped secant backtracking.
                    let s_lim = if !is_stoch_noise {
                        let sl = (brake.min(0.5) * s_prev_norm).max(u);
                        wall.r_cap = sl; sl
                    } else { (0.5 * s_prev_norm).max(u) };
                    spectral.apply_into(metric, g_prev, step_out);
                    let bt_eta = if metric.s_buf.is_empty() { *eta } else { *alpha_pre };
                    let bg_norm = pairwise_l2_norm(step_out);
                    let scale = bt_eta * (s_lim / (bt_eta * bg_norm).max(u)).min(1.0);
                    for so in step_out.iter_mut() { *so *= -scale; }
                }
                rolled_back = true;
            } else {
                for so in step_out.iter_mut() { *so *= brake; }
            }
        } else {
            wall.on_accept(r_glob);
            if beta_shell < 1.0 { for pi in p.iter_mut() { *pi *= beta_shell; } }
        }
    }
    (e_closed, accepted, rolled_back)
}

/// Scalar-only step output for zero-copy `tell_and_step_into` (0 PyArray1/list allocs per step).
#[derive(Debug, Clone, Copy)]
pub struct StepScalars {
    pub g_norm: f64, pub rayleigh_lambda: f64, pub chaos_chi: f64, pub frenet_coherence: f64,
    pub energy_ledger: f64, pub ledger_accepted: bool, pub phase_weights: [f64; 5],
    pub tau_glass: f64, pub credit_balance: f64, pub basin_reset: bool, pub escape_authorized: bool,
}

/// Lazy Rust MGS orthonormal basis (0 per-step cost, 0 extra memory; built only when esc_auth fires).
pub fn build_escape_basis(s_buf: &[Vec<f64>], s_prev: &[f64], max_rank: usize, mantissa_bits: u32) -> Vec<Vec<f64>> {
    use crate::numerics::pairwise_dot;
    let cap = max_rank.clamp(1, 4);
    let u_tol = u_mach_for_bits(mantissa_bits).sqrt();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(cap);
    for s in s_buf.iter().rev().map(Vec::as_slice).chain(core::iter::once(s_prev)) {
        if basis.len() >= cap { break; }
        let sn = pairwise_l2_norm(s);
        if sn <= u_tol { continue; }
        let mut v: Vec<f64> = s.iter().map(|&vi| vi / sn).collect();
        for q in &basis { let pr = pairwise_dot(q, &v); for (vi, &qi) in v.iter_mut().zip(q.iter()) { *vi -= pr * qi; } }
        let vn = pairwise_l2_norm(&v);
        if vn > u_tol { for vi in &mut v { *vi /= vn; } basis.push(v); }
    }
    basis
}
