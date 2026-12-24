//! Unified O(d) Rust CoreEngine: zero-alloc tell_and_step_into, WallState, lazy MGS escape_basis.

use crate::autodetector::PuzzleRouting;
use crate::budget_credit::CreditAccumulator;
use crate::chaos_filter::ChaosFilter;
use crate::energy_ledger::EnergyLedgerController;
use crate::energy_math::WallState;
use crate::engine_step::{compute_safe_step_into, evaluate_secant_and_control, StepDiagnosticsRaw};
use crate::engine_step_safe::build_escape_basis;
use crate::numerics::{pairwise_l2_norm, scale_covariant_eps, u_mach_for_bits};
use crate::phase_switcher::PhaseSwitcher;
use crate::signed_secant::SignedSecantMetric;
use crate::spectral_block::SpectralBlockMetric;

pub use crate::engine_step::{CoreAblation, EngineStepOut};
pub use crate::engine_step_safe::StepScalars;

/// Stateful O(d) core engine with SignedSecant (m=6) + optional 2D SpectralBlock (<= 20*d + 8).
pub struct CoreEngine {
    pub x: Vec<f64>, pub x_sf_avg: Vec<f64>, pub p: Vec<f64>,
    g_prev: Vec<f64>, s_prev: Vec<f64>, f_prev: f64, eta: f64, alpha_pre: f64,
    sf_count: u64, step_num: u64, just_escaped: bool, ess_fraction: f64,
    swarm_size: usize, mantissa_bits: u32, ablation: CoreAblation,
    chaos: ChaosFilter, switcher: PhaseSwitcher, credit: CreditAccumulator,
    ledger: EnergyLedgerController, wall: WallState, metric: SignedSecantMetric,
    spectral: SpectralBlockMetric, prev_routing: Option<PuzzleRouting>,
    pub last_routing: [f64; 10],
}

impl CoreEngine {
    pub fn new(x0: Vec<f64>, eps_ovh: f64, mantissa_bits: u32, ablation: CoreAblation) -> Self { Self::new_with_blocks(x0, eps_ovh, mantissa_bits, ablation, Vec::new()) }
    pub fn new_with_blocks(x0: Vec<f64>, eps_ovh: f64, mantissa_bits: u32, ablation: CoreAblation, block_shapes: Vec<(usize, usize)>) -> Self {
        Self::try_new_with_blocks(x0, eps_ovh, mantissa_bits, ablation, block_shapes).expect("invalid block_shapes")
    }
    pub fn try_new_with_blocks(x0: Vec<f64>, eps_ovh: f64, mantissa_bits: u32, ablation: CoreAblation, block_shapes: Vec<(usize, usize)>) -> Result<Self, String> {
        let (d, spectral) = (x0.len(), SpectralBlockMetric::try_new(x0.len(), block_shapes)?);
        Ok(Self {
            x_sf_avg: x0.clone(), x: x0, p: vec![0.0; d], g_prev: vec![0.0; d], s_prev: vec![0.0; d],
            f_prev: f64::INFINITY, eta: 0.0, alpha_pre: 1.0, sf_count: 1, step_num: 0, just_escaped: false,
            ess_fraction: 1.0, swarm_size: 8, mantissa_bits, ablation, chaos: ChaosFilter::new(d, 8),
            switcher: PhaseSwitcher::default(), credit: CreditAccumulator::new(eps_ovh, 32.0),
            ledger: EnergyLedgerController::new(0.0, 0.0), wall: WallState::default(),
            metric: SignedSecantMetric::new(6), spectral, prev_routing: None, last_routing: [0.5; 10],
        })
    }
    pub fn tell_and_step(&mut self, f_val: f64, grad: &[f64]) -> EngineStepOut { self.tell_and_step_hvp(f_val, grad, 2) }
    pub fn tell_and_step_hvp(&mut self, f_val: f64, grad: &[f64], hvp_cost: usize) -> EngineStepOut {
        let mut x_next = vec![0.0_f64; self.x.len()];
        let s = self.tell_and_step_into(f_val, grad, hvp_cost, &mut x_next);
        EngineStepOut {
            x_next, rayleigh_lambda: s.rayleigh_lambda, chaos_chi: s.chaos_chi, frenet_coherence: s.frenet_coherence,
            energy_ledger: s.energy_ledger, ledger_accepted: s.ledger_accepted, phase_weights: s.phase_weights,
            routing_weights: self.last_routing, tau_glass: s.tau_glass, credit_balance: s.credit_balance,
            basin_reset: s.basin_reset, escape_authorized: s.escape_authorized,
        }
    }

    /// Zero-alloc step writing x_next directly into caller's `x_out` buffer (used as step scratch).
    pub fn tell_and_step_into(&mut self, f_val: f64, grad: &[f64], hvp_cost: usize, x_out: &mut [f64]) -> StepScalars {
        let d = self.x.len();
        if d == 0 || grad.len() != d || x_out.len() != d || !f_val.is_finite() || !grad.iter().all(|v| v.is_finite()) || !self.x.iter().all(|v| v.is_finite()) {
            if x_out.len() == d { x_out.copy_from_slice(&self.x); }
            return StepScalars { g_norm: f64::NAN, rayleigh_lambda: 0.0, chaos_chi: 1.0, frenet_coherence: 1.0, energy_ledger: self.ledger.last_energy, ledger_accepted: false, phase_weights: [1.0, 0.0, 0.0, 0.0, 0.0], tau_glass: 1.0, credit_balance: self.credit.balance, basin_reset: false, escape_authorized: false };
        }
        let (u, g_norm, x_norm) = (u_mach_for_bits(self.mantissa_bits), pairwise_l2_norm(grad), pairwise_l2_norm(&self.x));
        self.step_num += 1; self.credit.tick_base_step();
        let has_history = self.step_num > 1 && !self.just_escaped;
        let will_reject = self.ablation.energy_ledger && has_history && (f_val - self.ledger.f_ref).max(0.0) > self.ledger.last_energy;
        let diag = if !has_history {
            let scale_x = x_norm.max((self.x.len() as f64).sqrt().recip());
            if self.step_num == 1 {
                self.eta = if g_norm > scale_covariant_eps(1.0, u) { (0.25 * scale_x / g_norm).min(1.0e100) } else { 0.5 };
                self.ledger = EnergyLedgerController::new((0.25 * g_norm * scale_x).min(1.0e300), f_val);
            }
            self.just_escaped = false;
            StepDiagnosticsRaw {
                lam: 0.0, lam_pre: 0.0, chi: 1.0, frenet: 1.0, w_k: 1.0, cos_sy: 1.0, coh_ct: 1.0, tau_glass: 0.0,
                tau_saddle: 0.0, lipschitz_lt: 0.0, cubic_alpha: 0.5, grad_coherent: true, pi: [1.0, 0.0, 0.0, 0.0, 0.0],
                basin_reset: false, routing: self.prev_routing.unwrap_or(PuzzleRouting { weights: [0.5; 10] }),
            }
        } else {
            evaluate_secant_and_control(
                self.f_prev, f_val, x_norm, &self.s_prev, &self.g_prev, grad, &mut self.p, &mut self.eta, &mut self.alpha_pre,
                will_reject, &mut self.wall, self.ess_fraction, self.swarm_size, self.mantissa_bits, self.ablation,
                &mut self.chaos, &mut self.switcher, &mut self.prev_routing, &mut self.metric, &mut self.spectral, x_out,
            )
        };
        if diag.basin_reset { self.x_sf_avg.copy_from_slice(&self.x); self.sf_count = 1; self.wall.reset(); }
        let (e_closed, accepted, rolled_back) = compute_safe_step_into(
            &self.x, &mut self.p, grad, &self.g_prev, &self.s_prev, &mut self.eta, &mut self.alpha_pre, f_val, x_norm, g_norm,
            has_history, &diag, &mut self.wall, self.mantissa_bits, self.ablation, &self.chaos, &mut self.ledger,
            &self.metric, &mut self.spectral, x_out,
        );
        if rolled_back {
            for ((xi, sp), sb) in self.x.iter_mut().zip(self.s_prev.iter_mut()).zip(x_out.iter_mut()) { *xi = (*xi - *sp) + *sb; *sp = *sb; *sb = *xi; }
        } else {
            if self.step_num > 1 && !diag.basin_reset {
                self.sf_count += 1; let inv = 1.0 / (self.sf_count as f64);
                for (xa, &xi) in self.x_sf_avg.iter_mut().zip(self.x.iter()) { *xa += inv * (xi - *xa); }
            }
            for ((xi, sp), sb) in self.x.iter_mut().zip(self.s_prev.iter_mut()).zip(x_out.iter_mut()) { *sp = *sb; *xi += *sb; *sb = *xi; }
            self.g_prev.copy_from_slice(grad); self.f_prev = f_val;
        }
        self.last_routing = diag.routing.weights;
        let route_esc = self.last_routing[2].max(self.last_routing[4]).max(self.last_routing[5]);
        let want = (diag.pi[1] + diag.pi[2] + diag.pi[4]) > 0.25 || route_esc > 0.25 || diag.tau_glass > 0.0 || diag.lam < 0.0;
        let escape_authorized = if self.ablation.credit_amortizer { want && self.credit.max_affordable_evals() >= self.credit.min_tier_cost(hvp_cost) } else { want };
        StepScalars { g_norm, rayleigh_lambda: diag.lam, chaos_chi: diag.chi, frenet_coherence: diag.frenet, energy_ledger: e_closed, ledger_accepted: accepted, phase_weights: diag.pi, tau_glass: diag.tau_glass, credit_balance: self.credit.balance, basin_reset: diag.basin_reset, escape_authorized }
    }

    pub fn escape_basis(&self, max_rank: usize) -> Vec<Vec<f64>> { build_escape_basis(&self.metric.s_buf, &self.s_prev, max_rank, self.mantissa_bits) }
    pub fn spectral_sam_perturbation(&self, grad: &[f64], dt: f64, c_speed: f64, tau_glass: f64) -> Vec<f64> { self.spectral.spectral_sam_perturbation(&self.metric, grad, dt, c_speed, tau_glass) }
    pub fn accept_escape(&mut self, x_new: &[f64], f_new: f64) {
        if self.x.is_empty() || x_new.len() != self.x.len() || !f_new.is_finite() || !x_new.iter().all(|v| v.is_finite()) { return; }
        self.x.copy_from_slice(x_new); self.x_sf_avg.copy_from_slice(x_new); self.p.fill(0.0); self.g_prev.fill(0.0);
        self.s_prev.fill(0.0); self.chaos.reset_window(); self.metric.clear(); self.spectral.clear(); self.wall.reset();
        self.alpha_pre = 1.0; self.sf_count = 1; self.f_prev = f_new; self.just_escaped = true;
        let pot = self.ledger.shifted_potential(f_new); let _ = self.ledger.reconcile(pot);
    }
    pub fn debit_escape(&mut self, actual_evals: f64, f_before: f64, f_after: f64) -> u8 { self.credit.debit_escape(actual_evals, f_before, f_after) as u8 }
    pub fn max_escape_evals(&self) -> usize { self.credit.max_affordable_evals() }
    pub fn amortized_ratio(&self) -> f64 { self.credit.amortized_ratio() }
    pub fn current_tier(&self) -> u8 { self.credit.current_tier as u8 }
    pub fn set_swarm_ess(&mut self, ess_fraction: f64, swarm_size: usize) { self.ess_fraction = ess_fraction.clamp(0.0, 1.0); self.swarm_size = swarm_size.max(1); }
    pub fn memory_scalars(&self) -> usize {
        self.x.len() + self.x_sf_avg.len() + self.p.len() + self.g_prev.len()
            + self.s_prev.len() + self.chaos.memory_scalars() + self.metric.memory_scalars() + self.spectral.memory_scalars()
    }
}
