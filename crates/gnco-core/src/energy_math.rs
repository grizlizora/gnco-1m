//! Energy math primitives for Gap 6 & relativistic scaling, Cubic Hermite & WallState.

use crate::numerics::u_mach_for_bits;

#[derive(Debug, Clone, Copy)]
pub struct LedgerSnapshot {
    pub potential_excess: f64, pub memory_psi: f64, pub momentum_norm_sq: f64,
    pub c_speed: f64, pub thermostat_mass_q: f64, pub thermostat_xi: f64,
    pub kl_weight_div: f64, pub tau_w: f64, pub homotopy_energy: f64, pub reservoir_b: f64,
}

/// O(1) 3-scalar anharmonic wall tracker for singular non-Lipschitz walls ().
#[derive(Debug, Clone, Copy)]
pub struct WallState {
    pub tau_g_ema: f64,
    pub l_ema: f64,
    pub r_cap: f64,
}

impl Default for WallState {
    fn default() -> Self { Self { tau_g_ema: 0.0, l_ema: 0.0, r_cap: f64::INFINITY } }
}

impl WallState {
    pub fn reset(&mut self) { self.tau_g_ema = 0.0; self.l_ema = 0.0; self.r_cap = f64::INFINITY; }

    /// Updates anharmonicity EMA and accepted-step Lipschitz EMA.
    pub fn observe(&mut self, tau_glass: f64, l_t: f64, accepted: bool) {
        self.tau_g_ema = 0.5 * self.tau_g_ema + 0.5 * tau_glass.clamp(0.0, 1.0);
        if accepted && l_t.is_finite() && l_t > 0.0 {
            self.l_ema = if self.l_ema <= 0.0 { l_t } else { 0.5 * self.l_ema + 0.5 * l_t };
        }
    }

    /// Effective relativistic radius min(r_glob, R_anh, r_cap); equals r_glob.min(r_cap) when tau_g_ema == 0.
    pub fn effective_radius(&self, r_glob: f64, s_prev_norm: f64, g_norm: f64, l_t: f64, u: f64) -> f64 {
        let mut r_eff = r_glob.min(self.r_cap);
        if self.tau_g_ema > u {
            let l_ref = l_t.max(self.l_ema).max(u);
            let l_ratio = if self.l_ema > u { (l_t / self.l_ema).max(1.0) } else { 1.0 };
            let r_num = s_prev_norm.max(g_norm / l_ref).max(u);
            let r_anh = r_num / (self.tau_g_ema * l_ratio.sqrt());
            if r_anh.is_finite() && r_anh > u { r_eff = r_eff.min(r_anh); }
        }
        r_eff.max(u)
    }

    pub fn on_accept(&mut self, r_glob: f64) {
        if self.r_cap.is_finite() {
            self.r_cap *= 2.0;
            if self.r_cap > r_glob { self.r_cap = f64::INFINITY; }
        }
    }
}

/// 0-eval exact Cubic Hermite minimizer on [0, 1] (Nocedal & Wright Eq. 3.59, ).
#[inline]
pub fn cubic_hermite_alpha(f0: f64, f1: f64, g0: f64, g1: f64, mantissa_bits: u32) -> f64 {
    let u = u_mach_for_bits(mantissa_bits);
    let (lo, hi) = (u.sqrt(), 1.0 - u.sqrt());
    let quad_fb = if g1 > g0 + u && g0 < 0.0 { (-g0 / (g1 - g0)).clamp(lo, hi) } else { 0.5 };
    if ![f0, f1, g0, g1].iter().all(|v| v.is_finite()) { return quad_fb; }
    let d1 = g0 + g1 - 3.0 * (f1 - f0);
    let disc = d1 * d1 - g0 * g1;
    if !disc.is_finite() || disc < 0.0 { return quad_fb; }
    let d2 = disc.sqrt();
    let denom = g1 - g0 + 2.0 * d2;
    if !denom.is_finite() || denom.abs() <= u { return quad_fb; }
    let alpha = 1.0 - (g1 + d2 - d1) / denom;
    if alpha.is_finite() { alpha.clamp(lo, hi) } else { quad_fb }
}

#[inline]
pub fn relativistic_kinetic(p_norm_sq: f64, c_speed: f64) -> (f64, f64) {
    let c = c_speed.max(u_mach_for_bits(53));
    let (p2, c2) = (p_norm_sq.max(0.0), c * c);
    let ratio = if c2.is_finite() { p2 / c2 } else { 0.0 };
    let gamma = (1.0 + ratio).sqrt();
    let kin = if p2.is_finite() { p2 / (gamma + 1.0) } else if c2.is_finite() { c2 * (ratio / (gamma + 1.0)) } else { 0.0 };
    (gamma, kin)
}

#[inline]
pub fn relativistic_scale_factor(k_target: f64, q: f64, v: f64, c_speed: f64) -> f64 {
    if k_target <= 0.0 || q <= 0.0 || ![k_target, q, v, c_speed].iter().all(|x| x.is_finite()) { return 0.0; }
    let c = c_speed.max(u_mach_for_bits(53));
    let r = k_target / q;
    let radicand = 2.0 * r + r * r * (v.max(0.0) / (c * c));
    if radicand.is_finite() && radicand > 0.0 { radicand.sqrt() } else { 0.0 }
}

pub fn master_energy(s: LedgerSnapshot) -> f64 {
    let (_, kinetic) = relativistic_kinetic(s.momentum_norm_sq, s.c_speed);
    let thermo = 0.5 * s.thermostat_mass_q.max(0.0) * s.thermostat_xi * s.thermostat_xi;
    s.potential_excess.max(0.0) + s.memory_psi.max(0.0) + kinetic + thermo
        + s.tau_w.max(0.0) * s.kl_weight_div.max(0.0) + s.homotopy_energy.max(0.0) + s.reservoir_b.max(0.0)
}

pub fn covariant_metric_transport(p: &mut [f64], diag_old: &[f64], diag_new: &[f64]) {
    let eps = u_mach_for_bits(53);
    for ((pi, &go), &gn) in p.iter_mut().zip(diag_old.iter()).zip(diag_new.iter()) {
        *pi *= (gn.max(eps) / go.max(eps)).sqrt();
    }
}

pub fn wfr_chemical_dissipation(energies: &[f64], weights: &[f64], tau_w: f64, kappa_w: f64) -> f64 {
    if weights.is_empty() { return 0.0; }
    let (m_f, eps) = (weights.len() as f64, u_mach_for_bits(53));
    let phi: Vec<f64> = energies.iter().zip(weights.iter())
        .map(|(&ej, &wj)| ej + tau_w * (m_f * wj.max(eps)).ln()).collect();
    let mean_phi: f64 = phi.iter().zip(weights.iter()).map(|(&p, &w)| w * p).sum();
    let var_phi: f64 = phi.iter().zip(weights.iter()).map(|(&p, &w)| w * (p - mean_phi).powi(2)).sum();
    -kappa_w.max(0.0) * var_phi.max(0.0)
}
