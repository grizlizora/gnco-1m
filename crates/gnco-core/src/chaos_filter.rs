//! Gap 5 + Zero-alloc in-place Frenet-Serret coherence tau_t, W_K, SNR_FP & safe deadbeat.

use crate::numerics::{pairwise_dot, pairwise_l2_sq, scale_covariant_eps, u_mach_for_bits};

/// Diagnostic output of the surgical chaos filter.
#[derive(Debug, Clone, Copy)]
pub struct ChaosVerdict {
    pub frenet_coherence: f64, pub work_to_action: f64, pub chaos_chi: f64,
    pub snr_fp: f64, pub is_escape_mode: bool, pub deadbeat_applied: bool, pub deadbeat_scale: f64,
}

/// Parameters for one deadbeat projection check along a curvature eigen-direction.
#[derive(Debug, Clone, Copy)]
pub struct DeadbeatParams {
    pub eta: f64, pub lambda_i: f64, pub frenet_tau: f64, pub w_k: f64, pub x_norm: f64, pub mantissa_bits: u32,
}

/// Stateful O(d) Frenet-Serret curvature-normal parallel-transport tracker (0 heap allocs/step).
#[derive(Debug, Clone)]
pub struct ChaosFilter {
    prev_tangent: Vec<f64>,
    prev_normal: Vec<f64>,
    net_displacement: Vec<f64>,
    total_path_len: f64,
    window_steps: usize,
    max_window: usize,
}

impl ChaosFilter {
    pub fn new(dim: usize, max_window: usize) -> Self {
        Self {
            prev_tangent: Vec::new(), prev_normal: Vec::new(),
            net_displacement: vec![0.0; dim], total_path_len: 0.0,
            window_steps: 0, max_window: max_window.max(2),
        }
    }

    pub fn memory_scalars(&self) -> usize {
        self.prev_tangent.len() + self.prev_normal.len() + self.net_displacement.len()
    }

    pub fn reset_window(&mut self) {
        self.prev_tangent.clear(); self.prev_normal.clear();
        self.net_displacement.fill(0.0); self.total_path_len = 0.0; self.window_steps = 0;
    }

    /// Zero-alloc exact Frenet-Serret coherence tau_t in [-1, 1] and work-to-action W_K in [0, 1].
    pub fn update_frenet(&mut self, step: &[f64], mantissa_bits: u32) -> (f64, f64) {
        let u = u_mach_for_bits(mantissa_bits);
        let step_norm = pairwise_l2_sq(step).sqrt();
        if !step_norm.is_finite() || step_norm <= scale_covariant_eps(step_norm, u) { return (1.0, 1.0); }
        if self.window_steps >= self.max_window {
            self.net_displacement.fill(0.0); self.total_path_len = 0.0; self.window_steps = 0;
        }
        for (acc, &si) in self.net_displacement.iter_mut().zip(step.iter()) { *acc += si; }
        self.total_path_len += step_norm;
        self.window_steps += 1;
        let disp_norm = pairwise_l2_sq(&self.net_displacement).sqrt();
        let w_k = if disp_norm.is_finite() && self.total_path_len.is_finite() && self.total_path_len > 0.0 {
            (disp_norm / self.total_path_len).clamp(0.0, 1.0)
        } else { 1.0 };
        let inv_s = 1.0 / step_norm;
        if self.prev_tangent.is_empty() {
            self.prev_tangent.resize(step.len(), 0.0);
            for (tp, &si) in self.prev_tangent.iter_mut().zip(step.iter()) { *tp = si * inv_s; }
            return (1.0, w_k);
        }
        let c = (pairwise_dot(&self.prev_tangent, step) * inv_s).clamp(-1.0, 1.0);
        let n_sq = (1.0 - c * c).max(0.0);
        let n_norm = n_sq.sqrt();
        let eps1 = scale_covariant_eps(1.0, u);
        let tau = if n_norm <= eps1 {
            if c >= 0.0 { 1.0 } else { -1.0 }
        } else {
            let tau_val = if self.prev_normal.is_empty() {
                self.prev_normal.resize(step.len(), 0.0);
                1.0
            } else if 1.0 + c <= eps1 {
                -1.0
            } else {
                // Exact parallel-transport identity: tau = <t_k, n_{k-1}> / sqrt(1 - c^2).
                let a = pairwise_dot(&self.prev_normal, step) * inv_s;
                (a / n_norm).clamp(-1.0, 1.0)
            };
            let inv_n = 1.0 / n_norm;
            for ((np, &tp), &si) in self.prev_normal.iter_mut().zip(self.prev_tangent.iter()).zip(step.iter()) {
                *np = (c * (si * inv_s) - tp) * inv_n;
            }
            tau_val
        };
        for (tp, &si) in self.prev_tangent.iter_mut().zip(step.iter()) { *tp = si * inv_s; }
        (tau, w_k)
    }

    /// Preserves chi > +1 escape modes, coherent curved bridges, and FP-swamped steps; safe floor 0.25.
    pub fn apply_deadbeat(&self, step: &mut [f64], mode_dir: &[f64], p: DeadbeatParams) -> ChaosVerdict {
        let u = u_mach_for_bits(p.mantissa_bits);
        let chi = 1.0 - p.eta * p.lambda_i;
        let dir_sq = pairwise_l2_sq(mode_dir);
        let step_proj = if dir_sq > u { pairwise_dot(step, mode_dir).abs() / dir_sq.sqrt() } else { 0.0 };
        let snr_fp = step_proj / (u * (p.x_norm.abs() + step_proj).max(u));
        let pass = |is_escape_mode| ChaosVerdict {
            frenet_coherence: p.frenet_tau, work_to_action: p.w_k, chaos_chi: chi, snr_fp,
            is_escape_mode, deadbeat_applied: false, deadbeat_scale: 1.0,
        };
        if chi > 1.0 { return pass(true); }
        let eta_lam = p.eta * p.lambda_i;
        let coherent_progress = p.frenet_tau > 0.0 && p.w_k > 0.0;
        if !(chi < -1.0 && !coherent_progress && snr_fp > 1.0) || dir_sq <= u || eta_lam <= 0.0 {
            return pass(false);
        }
        let scale = (1.0 / eta_lam).max(0.25);
        let coeff = (scale - 1.0) * pairwise_dot(step, mode_dir) / dir_sq;
        for (si, &ui) in step.iter_mut().zip(mode_dir.iter()) { *si += coeff * ui; }
        ChaosVerdict {
            frenet_coherence: p.frenet_tau, work_to_action: p.w_k, chaos_chi: chi, snr_fp,
            is_escape_mode: false, deadbeat_applied: true, deadbeat_scale: scale,
        }
    }
}
