//! Gap 6 + Zero-alloc Relativistic Zhang-Hager/Raydan Ledger & O-B-A-O Leapfrog.

pub use crate::energy_math::{
    covariant_metric_transport, cubic_hermite_alpha, master_energy, relativistic_kinetic, relativistic_scale_factor,
    wfr_chemical_dissipation, LedgerSnapshot, WallState,
};
use crate::numerics::{pairwise_dot, pairwise_l2_norm, pairwise_l2_sq, u_mach_for_bits};
/// Regenerative Zhang-Hager/Raydan non-monotone ledger with exact 1-cocycle f_ref gauge invariance.
#[derive(Debug, Clone)]
pub struct EnergyLedgerController {
    pub reservoir_b: f64, pub e_max: f64, pub last_energy: f64,
    pub thermostat_xi: f64, pub f_ref: f64, pub zh_q: f64,
}
impl EnergyLedgerController {
    pub fn new(initial_reservoir: f64, initial_f: f64) -> Self {
        let b0 = if initial_reservoir.is_finite() { initial_reservoir.clamp(0.0, 1.0e300) } else { 0.0 };
        let f0 = if initial_f.is_finite() { initial_f } else { 0.0 };
        Self { reservoir_b: b0, e_max: b0, last_energy: b0, thermostat_xi: 0.0, f_ref: f0, zh_q: 1.0 }
    }

    /// Exact 1-cocycle covariant gauge shift (E_t + f_ref invariant, U_t >= 0); rejects NaN/Inf.
    pub fn shifted_potential(&mut self, f_val: f64) -> f64 {
        if !f_val.is_finite() { return f64::INFINITY; }
        if f_val < self.f_ref {
            let delta = (self.f_ref - f_val).min(1.0e300);
            self.f_ref = f_val;
            self.last_energy = (self.last_energy + delta).min(1.0e300);
            self.e_max = (self.e_max + delta).min(1.0e300);
            return 0.0;
        }
        let diff = f_val - self.f_ref;
        if diff.is_finite() { diff.max(0.0) } else { f64::INFINITY }
    }

    /// Euclidean O-B-A-O conformal-symplectic leapfrog enforcing ||v|| < c_speed.
    pub fn conformal_step(
        &mut self, p: &mut [f64], grad: &[f64], dt: f64, c_speed: f64, proposed_deposit: f64,
    ) -> (Vec<f64>, f64, f64) {
        self.reservoir_b -= proposed_deposit.max(0.0).min(self.reservoir_b);
        let half_damp = if self.thermostat_xi <= 0.0 || !dt.is_finite() { 1.0 } else { (-0.5 * self.thermostat_xi * dt).clamp(-700.0, 0.0).exp() };
        for (pi, &gi) in p.iter_mut().zip(grad.iter()) { *pi = half_damp * (*pi) - dt * gi; }
        let (gamma, _) = relativistic_kinetic(pairwise_l2_sq(p), c_speed);
        let step: Vec<f64> = p.iter().map(|&pi| dt * pi / gamma).collect();
        for pi in p.iter_mut() { *pi *= half_damp; }
        (step.clone(), relativistic_kinetic(pairwise_l2_sq(p), c_speed).1, pairwise_dot(grad, &step))
    }

    /// Zero-alloc Preconditioned O-B-A-O leapfrog writing step directly into `step_out`.
    pub fn preconditioned_conformal_step_into<F: FnMut(&[f64], &mut [f64])>(
        &mut self, p: &mut [f64], grad: &[f64], mut apply_b_into: F, dt: f64, c_speed: f64, step_out: &mut [f64],
    ) -> (f64, f64, f64) {
        let half_damp = if self.thermostat_xi <= 0.0 || !dt.is_finite() { 1.0 } else { (-0.5 * self.thermostat_xi * dt).clamp(-700.0, 0.0).exp() };
        for (pi, &gi) in p.iter_mut().zip(grad.iter()) { *pi = half_damp * (*pi) - dt * gi; }
        apply_b_into(p, step_out);
        let (v_sq, p_bp, c) = (pairwise_l2_sq(step_out), pairwise_dot(p, step_out).max(0.0), c_speed.max(u_mach_for_bits(53)));
        let (hd2, finite_sq) = (half_damp * half_damp, v_sq.is_finite() && (c * c).is_finite());
        let (v_n, g_mid) = if finite_sq { (0.0, relativistic_kinetic(v_sq, c_speed).0) } else {
            let vn = pairwise_l2_norm(step_out); (vn, (1.0 + (vn / c).powi(2)).sqrt())
        };
        let scale = dt / g_mid;
        for si in step_out.iter_mut() { *si *= scale; }
        for pi in p.iter_mut() { *pi *= half_damp; }
        let q_end = (p_bp * hd2).min(1.0e300);
        if finite_sq {
            let v_end = (v_sq * hd2).min(1.0e300);
            (q_end / (relativistic_kinetic(v_end, c_speed).0 + 1.0), q_end, v_end)
        } else {
            let vn_e = v_n * half_damp;
            (q_end / ((1.0 + (vn_e / c).powi(2)).sqrt() + 1.0), q_end, (vn_e * vn_e).min(1.0e300))
        }
    }
    /// Allocating wrapper preserved for backward compatibility.
    pub fn preconditioned_conformal_step<F: Fn(&[f64]) -> Vec<f64>>(
        &mut self, p: &mut [f64], grad: &[f64], apply_b: F, dt: f64, c_speed: f64,
    ) -> (Vec<f64>, f64, f64, f64) {
        let mut step = vec![0.0_f64; p.len()];
        let (kin, q, v) = self.preconditioned_conformal_step_into(p, grad, |w, o| o.copy_from_slice(&apply_b(w)), dt, c_speed, &mut step);
        (step, kin, q, v)
    }

    /// Backward-compatible 8-arg wrapper defaulting tau_glass = 1.0 (strict ZH).
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_zhang_hager(
        &mut self, u_pot: f64, k_kin: f64, q_metric: f64, v_sq: f64, c_speed: f64,
        dim: usize, cos_sy: f64, w_k: f64,
    ) -> (f64, bool, f64, f64) {
        self.reconcile_zhang_hager_gated(u_pot, k_kin, q_metric, v_sq, c_speed, dim, cos_sy, w_k, 1.0)
    }

    /// Raydan/Zhang-Hager non-monotone slack on exact harmonics (tau_glass <= sqrt(eps)).
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_zhang_hager_gated(
        &mut self, u_pot: f64, k_kin: f64, q_metric: f64, v_sq: f64, c_speed: f64,
        dim: usize, cos_sy: f64, w_k: f64, tau_glass: f64,
    ) -> (f64, bool, f64, f64) {
        let eps = u_mach_for_bits(53);
        let m_eff = ((dim + 2) as f64).log2().ceil().max(2.0);
        let gamma_t = if tau_glass <= eps.sqrt() { 1.0 - 1.0 / m_eff } else {
            (1.0 - 1.0 / m_eff) * (1.0 - 0.5 * (1.0 + cos_sy.clamp(-1.0, 1.0)) * w_k.clamp(0.0, 1.0))
        };
        if !u_pot.is_finite() || !k_kin.is_finite() { self.reservoir_b = 0.0; return (self.last_energy, false, 0.0, 1.0); }
        let (u, k) = (u_pot.max(0.0), k_kin.max(0.0));
        if (u + k).is_finite() && u + k <= self.last_energy {
            let q_new = (gamma_t * self.zh_q + 1.0).min(1.0e12);
            let e_new = ((gamma_t * self.zh_q / q_new) * self.last_energy + (u + k) / q_new).min(1.0e300);
            if e_new.is_finite() {
                self.zh_q = q_new; self.last_energy = e_new;
                self.reservoir_b = (e_new - (u + k)).clamp(0.0, 1.0e300);
                return (e_new, true, 1.0, 0.0);
            }
        }
        if u <= self.last_energy {
            let k_allow = (self.last_energy - u).max(0.0);
            let beta = relativistic_scale_factor(k_allow, q_metric, v_sq, c_speed).clamp(0.0, 1.0);
            self.reservoir_b = 0.0;
            return (self.last_energy, true, beta, 0.0);
        }
        let omega = ((u - self.last_energy) / self.last_energy.max(eps)).clamp(0.0, 1.0e300);
        self.reservoir_b = 0.0; self.e_max = self.e_max.max(u.min(1.0e300));
        (u, false, 0.0, omega)
    }

    pub fn reconcile(&mut self, new_phys_energy: f64) -> (f64, bool) {
        if !new_phys_energy.is_finite() { self.reservoir_b = 0.0; return (self.last_energy, false); }
        let (phys, raw) = (new_phys_energy.clamp(0.0, 1.0e300), (new_phys_energy.clamp(0.0, 1.0e300) + self.reservoir_b).min(1.0e300));
        if raw <= self.last_energy { self.last_energy = raw; return (raw, true); }
        let excess = raw - self.last_energy;
        if excess <= self.reservoir_b {
            self.reservoir_b -= excess; self.last_energy = (phys + self.reservoir_b).min(1.0e300);
            return (self.last_energy, true);
        }
        self.reservoir_b = 0.0; self.e_max = self.e_max.max(phys); (phys, false)
    }
}
