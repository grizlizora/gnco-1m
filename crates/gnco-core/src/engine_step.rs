//! Secant evaluation, reject-before-secant guard, secant_clean ABB & zero-alloc control.

use crate::autodetector::{diagnose_landscape, route_puzzles, PuzzleRouting};
use crate::chaos_filter::ChaosFilter;
use crate::energy_math::{cubic_hermite_alpha, WallState};
use crate::numerics::{pairwise_dot, pairwise_l2_sq, scale_covariant_eps, u_mach_for_bits};
use crate::phase_switcher::{PhaseObservables, PhaseSwitcher};
use crate::secant_thermo::compute_secant_metrics_diff;
use crate::signed_secant::SignedSecantMetric;
use crate::spectral_block::SpectralBlockMetric;

pub use crate::engine_step_safe::compute_safe_step_into;

#[derive(Debug, Clone)]
pub struct EngineStepOut {
    pub x_next: Vec<f64>, pub rayleigh_lambda: f64, pub chaos_chi: f64, pub frenet_coherence: f64,
    pub energy_ledger: f64, pub ledger_accepted: bool, pub phase_weights: [f64; 5],
    pub routing_weights: [f64; 10], pub tau_glass: f64, pub credit_balance: f64,
    pub basin_reset: bool, pub escape_authorized: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct CoreAblation {
    pub chaos_filter: bool, pub energy_ledger: bool, pub phase_switcher: bool,
    pub credit_amortizer: bool, pub autodetector: bool,
}

impl Default for CoreAblation {
    fn default() -> Self {
        Self { chaos_filter: true, energy_ledger: true, phase_switcher: true, credit_amortizer: true, autodetector: true }
    }
}

pub struct StepDiagnosticsRaw {
    pub lam: f64, pub lam_pre: f64, pub chi: f64, pub frenet: f64, pub w_k: f64,
    pub cos_sy: f64, pub coh_ct: f64, pub tau_glass: f64, pub tau_saddle: f64,
    pub lipschitz_lt: f64, pub cubic_alpha: f64, pub grad_coherent: bool,
    pub pi: [f64; 5], pub basin_reset: bool, pub routing: PuzzleRouting,
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_secant_and_control(
    f_prev: f64, f_val: f64, x_norm: f64, s_prev: &[f64], g_prev: &[f64], grad: &[f64],
    p: &mut [f64], eta: &mut f64, alpha_pre: &mut f64, will_reject: bool, wall: &mut WallState,
    ess_fraction: f64, swarm_size: usize, mantissa_bits: u32, ablation: CoreAblation,
    chaos: &mut ChaosFilter, switcher: &mut PhaseSwitcher, prev_routing: &mut Option<PuzzleRouting>,
    metric: &mut SignedSecantMetric, spectral: &mut SpectralBlockMetric, tmp_buf: &mut [f64],
) -> StepDiagnosticsRaw {
    let u = u_mach_for_bits(mantissa_bits);
    let m = compute_secant_metrics_diff(s_prev, g_prev, grad, f_val - f_prev, *eta, mantissa_bits);
    let (frenet, w_k) = chaos.update_frenet(s_prev, mantissa_bits);
    let coh_ct = 0.5 * (m.grad_align_cos + w_k * frenet);
    let lam_pre = if m.s_norm_sq > u * u {
        for ((ti, &gc), &gp) in tmp_buf.iter_mut().zip(grad.iter()).zip(g_prev.iter()) { *ti = gc - gp; }
        spectral.apply_in_place(metric, tmp_buf);
        pairwise_dot(s_prev, tmp_buf) / m.s_norm_sq
    } else { 0.0 };
    let eta_used = if metric.s_buf.is_empty() { *eta } else { *alpha_pre };
    let (chi_pre, c_ref) = (1.0 - eta_used * lam_pre, (x_norm.max(1.0) * 2.0) / eta_used.max(u).sqrt());
    let k_old = spectral.kinetic_energy_buf(metric, p, c_ref, tmp_buf);
    let (mut tau_nc, mut tau_saddle, mut tau_ill, mut tau_glass, mut tau_noise, mut tau_narrow, mut tau_fp) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let routing = if ablation.autodetector {
        let spec = diagnose_landscape(f_prev, f_val, s_prev, g_prev, grad, m, frenet, 0.0, mantissa_bits);
        (tau_nc, tau_saddle, tau_ill, tau_glass, tau_noise, tau_narrow, tau_fp) =
            (spec.tau[0], spec.tau[1], spec.tau[2], spec.tau[3], spec.tau[5], spec.tau[7], spec.tau[10]);
        let r = route_puzzles(spec, *prev_routing); *prev_routing = Some(r); r
    } else { PuzzleRouting { weights: [0.5; 10] } };
    wall.observe(tau_glass, m.lipschitz_lt, !will_reject);
    let g_snr = m.grad_align_cos.abs() * (s_prev.len() as f64).sqrt();
    let snr_thr = ((s_prev.len() + 2) as f64).ln().sqrt().max(2.0);
    let iso_var = 1.0 / (s_prev.len().max(1) as f64);
    let grad_coherent = g_snr > snr_thr || (g_snr > 0.5 && frenet > 0.5 && frenet < 1.0 - u.sqrt());
    let secant_clean = m.rayleigh_cos > u.sqrt().max(tau_glass) && tau_fp == 0.0
        && (tau_glass <= iso_var || (tau_glass < 0.5 && m.rayleigh_cos > 2.0 * tau_glass && g_snr > snr_thr));
    let cubic_alpha = cubic_hermite_alpha(f_prev, f_val, m.gs_prev, m.gs_prev + m.sy, mantissa_bits);

    // Reject-Before-Secant Guard — rejected singular walls never poison metric or eta.
    if !will_reject {
        let pushed = if grad_coherent || secant_clean {
            metric.push_gated_diff(s_prev, g_prev, grad, tau_glass, mantissa_bits)
        } else { false };
        if spectral.is_active() {
            let p_ref: &[f64] = if pairwise_l2_sq(p) > u { p } else { grad };
            spectral.update_diff(p_ref, s_prev, g_prev, grad, metric.gamma_0, tau_ill, tau_narrow, tau_noise, tau_saddle, mantissa_bits);
        }
        if pushed || spectral.is_active() { spectral.transport_relativistic_buf(metric, p, k_old, c_ref, mantissa_bits, tmp_buf); }
        let eta_scale = (x_norm.max(1.0) / m.g_curr_sq.sqrt().max(u)).clamp(u.sqrt(), 1.0 / u.sqrt());
        let (eps_s, eps_y, eps_g) = (scale_covariant_eps(x_norm * x_norm, u), scale_covariant_eps(m.g_curr_sq, u), scale_covariant_eps(1.0, u));
        let eta_safe = eta.max(u * eta_scale);
        let ln_next = if m.s_norm_sq <= eps_s && m.g_curr_sq > eps_g { eta_safe.ln() + (eta_scale / eta_safe).ln().asinh() }
            else if !grad_coherent && !secant_clean && m.rayleigh_lambda.abs() > u { eta_safe.ln() + ((1.0 / m.rayleigh_lambda.abs()).max(u * eta_scale) / eta_safe).ln().asinh() }
            else if chi_pre < -1.0 { eta_safe.ln() - 0.5 * (1.0 - coh_ct) * (1.0 - chi_pre).ln() }
            else if m.lipschitz_lt > u {
                let eta_bb = if m.sy > (eps_s * eps_y).sqrt() { (1.0 / m.lipschitz_lt) * m.rayleigh_cos.max(u.sqrt()).powf(-coh_ct) } else { 1.0 / m.lipschitz_lt };
                eta_safe.ln() + (eta_bb.max(u * eta_scale) / eta_safe).ln().asinh() + if m.sy <= 0.0 { coh_ct.max(0.0) } else { 0.0 }
            } else { eta_safe.ln() };
        *eta = ln_next.exp().clamp(u * eta_scale, (1.0 / u) * eta_scale);
        let ap_safe = alpha_pre.clamp(u, 1.0 / u.sqrt());
        let exp_ap = if secant_clean {
            tau_noise * tau_glass.max(tau_fp).max(tau_nc).cbrt()
        } else { tau_noise };
        let ap_target = if metric.s_buf.is_empty() { 1.0 } else { ((eta.max(u) / metric.gamma_0.max(u)).powf(exp_ap)).max(1.0) };
        if pushed && secant_clean {
            *alpha_pre = ap_target;
        } else {
            let ap_ln = if chi_pre < -1.0 { ap_safe.ln() - 0.5 * (1.0 - coh_ct) * (1.0 - chi_pre).ln() } else { ap_safe.ln() + (ap_target / ap_safe).ln().asinh() };
            *alpha_pre = ap_ln.exp().clamp(u, ap_target);
        }
    }
    let (pi, basin_reset) = if ablation.phase_switcher {
        switcher.step(PhaseObservables {
            chaos_chi: chi_pre, frenet_coherence: frenet, rayleigh_cos: m.rayleigh_cos,
            progress_rho: m.progress_rho, grad_ratio: m.grad_ratio, ess_fraction, swarm_size, window_k: 8,
        }, f_val)
    } else { ([1.0, 0.0, 0.0, 0.0, 0.0], false) };
    StepDiagnosticsRaw {
        lam: m.rayleigh_lambda, lam_pre, chi: chi_pre, frenet, w_k, cos_sy: m.rayleigh_cos,
        coh_ct, tau_glass, tau_saddle, lipschitz_lt: m.lipschitz_lt, cubic_alpha, grad_coherent, pi, basin_reset, routing,
    }
}
