//! Zero-alloc-on-hit Homogeneity-Invariant Lazy 2D Remez-3 Hybrid SPD Metric.

pub use crate::spectral_remez::{matrix_structure_tau, polar_express_remez3};

use crate::energy_math::{relativistic_kinetic, relativistic_scale_factor};
use crate::numerics::{pairwise_dot, pairwise_l2_sq, u_mach_for_bits};
use crate::signed_secant::SignedSecantMetric;
use crate::spectral_remez::{blend_2d_block, block_gram_and_tau, polar_express_from_gram};

/// Hybrid 2D Spectral-Secant Block Manager (empty shapes => zero-overhead 1D flat mode).
#[derive(Debug, Clone, Default)]
pub struct SpectralBlockMetric {
    pub shapes: Vec<(usize, usize)>, pub offsets: Vec<usize>, pub lambda: Vec<f64>,
    pub m_ops: Vec<Vec<f64>>, pub alphas: Vec<f64>, pub saddle_coef: Vec<f64>, pub s_dirs: Vec<Vec<f64>>,
    p_hat_prev: Vec<Vec<f64>>, m_hat: Vec<Vec<f64>>, tau_noise_prev: Vec<f64>,
    tau_mat_prev: Vec<f64>, alpha_ratio_prev: Vec<f64>, work_d: Vec<f64>,
}

impl SpectralBlockMetric {
    pub fn try_new(dim: usize, block_shapes: Vec<(usize, usize)>) -> Result<Self, String> {
        if block_shapes.is_empty() { return Ok(Self::default()); }
        let mut total = 0usize;
        for &(r, c) in &block_shapes {
            total = r.checked_mul(c).and_then(|s| total.checked_add(s)).ok_or("block_shapes overflow")?;
        }
        if total != dim { return Err(format!("block_shapes total ({total}) != dim ({dim})")); }
        let (mut offsets, mut off, n) = (Vec::with_capacity(block_shapes.len()), 0usize, block_shapes.len());
        for &(r, c) in &block_shapes { offsets.push(off); off += r * c; }
        Ok(Self {
            shapes: block_shapes, offsets, lambda: vec![0.0; n], m_ops: vec![Vec::new(); n],
            alphas: vec![0.0; n], saddle_coef: vec![0.0; n], s_dirs: vec![Vec::new(); n],
            p_hat_prev: vec![Vec::new(); n], m_hat: vec![Vec::new(); n], tau_noise_prev: vec![0.0; n],
            tau_mat_prev: vec![0.0; n], alpha_ratio_prev: vec![0.0; n], work_d: vec![0.0; dim],
        })
    }
    pub fn new(dim: usize, block_shapes: Vec<(usize, usize)>) -> Self { Self::try_new(dim, block_shapes).expect("invalid block_shapes") }
    pub fn is_active(&self) -> bool { !self.shapes.is_empty() }
    pub fn clear(&mut self) {
        self.lambda.fill(0.0); self.alphas.fill(0.0); self.saddle_coef.fill(0.0);
        self.tau_noise_prev.fill(0.0); self.tau_mat_prev.fill(0.0); self.alpha_ratio_prev.fill(0.0);
        for v in self.m_ops.iter_mut().chain(&mut self.s_dirs).chain(&mut self.p_hat_prev).chain(&mut self.m_hat) { v.clear(); }
    }
    pub fn memory_scalars(&self) -> usize {
        self.m_ops.iter().chain(&self.s_dirs).chain(&self.p_hat_prev).chain(&self.m_hat).map(Vec::len).sum::<usize>()
            + self.work_d.len() + 6 * self.lambda.len()
    }

    /// Homogeneity-invariant lazy Remez-3: checks sin(theta_p) BEFORE Gram/Remez (0-alloc on cache hit).
    #[allow(clippy::too_many_arguments)]
    pub fn update_diff(&mut self, p_vec: &[f64], s_prev: &[f64], g_prev: &[f64], grad: &[f64], gamma_0: f64, tau_ill: f64, tau_narrow: f64, tau_noise: f64, tau_saddle: f64, mantissa_bits: u32) {
        if self.shapes.is_empty() { return; }
        let (u, geom_gate) = (u_mach_for_bits(mantissa_bits), (1.0 - (1.0 - tau_ill) * (1.0 - tau_narrow)) * (1.0 - tau_saddle));
        for b in 0..self.shapes.len() {
            let ((r, c), off) = (self.shapes[b], self.offsets[b]);
            if r < 2 || c < 2 { continue; }
            let tau_n_eff = if r.min(c) <= 4 { tau_noise.clamp(0.0, 1.0) } else { tau_noise.clamp(0.0, 1.0).max(u.powf(0.25)) };
            let (eps_pol, pb, sb) = (u.sqrt().max(0.5 * tau_n_eff), &p_vec[off..off + r * c], &s_prev[off..off + r * c]);
            let p_norm = pairwise_l2_sq(pb).sqrt();
            let cache_hit = p_norm > u && !self.m_hat[b].is_empty() && self.p_hat_prev[b].len() == pb.len() && {
                let cos_p = (pairwise_dot(&self.p_hat_prev[b], pb) / p_norm).clamp(-1.0, 1.0);
                (1.0 - cos_p * cos_p).max(0.0).sqrt() <= eps_pol.sqrt() && (tau_n_eff - self.tau_noise_prev[b]).abs() <= eps_pol
            };
            if cache_hit {
                self.lambda[b] = 0.5 * (self.lambda[b] + self.tau_mat_prev[b] * geom_gate);
                if self.lambda[b] > u {
                    self.m_ops[b].resize(self.m_hat[b].len(), 0.0);
                    for (mo, &mh) in self.m_ops[b].iter_mut().zip(&self.m_hat[b]) { *mo = mh / p_norm; }
                    self.alphas[b] = gamma_0 * self.alpha_ratio_prev[b] * p_norm;
                } else { self.m_ops[b].clear(); self.alphas[b] = 0.0; }
            } else {
                let gram_opt = block_gram_and_tau(pb, r, c, mantissa_bits);
                self.tau_mat_prev[b] = gram_opt.as_ref().map_or(0.0, |g| g.tau_mat);
                self.lambda[b] = 0.5 * (self.lambda[b] + self.tau_mat_prev[b] * geom_gate);
                if self.lambda[b] > u {
                    if let Some(g) = gram_opt {
                        let (qb, m_op, _) = polar_express_from_gram(&g, tau_n_eff, mantissa_bits);
                        let ratio = (r.min(c) as f64 / r.max(c) as f64).sqrt() * (p_norm / (pairwise_dot(pb, &qb).max(0.0) + u));
                        self.alpha_ratio_prev[b] = ratio; self.alphas[b] = gamma_0 * ratio * p_norm;
                        self.p_hat_prev[b].resize(pb.len(), 0.0); self.m_hat[b].resize(m_op.len(), 0.0);
                        for (ph, &v) in self.p_hat_prev[b].iter_mut().zip(pb) { *ph = v / p_norm; }
                        for (mh, &v) in self.m_hat[b].iter_mut().zip(&m_op) { *mh = v * p_norm; }
                        self.tau_noise_prev[b] = tau_n_eff; self.m_ops[b] = m_op;
                    }
                } else { self.m_ops[b].clear(); self.alphas[b] = 0.0; }
            }
            let (mut s2, mut y2, mut sy) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..(r * c) { let (si, yi) = (sb[i], grad[off + i] - g_prev[off + i]); s2 += si * si; y2 += yi * yi; sy += si * yi; }
            if s2 > u && y2 > u && (sy / (s2 * y2).sqrt()) < -u.powf(0.25) && tau_saddle > u {
                self.saddle_coef[b] = (tau_saddle / (sy.abs() / s2).max(u)) / s2;
                if self.s_dirs[b].len() == sb.len() { self.s_dirs[b].copy_from_slice(sb); } else { self.s_dirs[b] = sb.to_vec(); }
            } else { self.saddle_coef[b] = 0.0; self.s_dirs[b].clear(); }
        }
    }
    fn blend_blocks(&self, inp: &[f64], out: &mut [f64]) {
        for b in 0..self.shapes.len() {
            let ((r, c), off, lam_b) = (self.shapes[b], self.offsets[b], self.lambda[b]);
            if r < 2 || c < 2 { continue; }
            let wb = &inp[off..off + r * c];
            if lam_b > 0.0 && !self.m_ops[b].is_empty() {
                blend_2d_block(&self.m_ops[b], wb, &mut out[off..off + r * c], r, c, 1.0 - lam_b, lam_b * self.alphas[b]);
            }
            if self.saddle_coef[b] > 0.0 && !self.s_dirs[b].is_empty() {
                let proj = self.saddle_coef[b] * pairwise_dot(&self.s_dirs[b], wb);
                for (oi, &si) in out[off..off + r * c].iter_mut().zip(&self.s_dirs[b]) { *oi += proj * si; }
            }
        }
    }
    pub fn apply_in_place(&mut self, secant: &SignedSecantMetric, buf: &mut [f64]) {
        if self.shapes.is_empty() { secant.apply_in_place(buf); return; }
        secant.apply_into(buf, &mut self.work_d);
        let mut out = core::mem::take(&mut self.work_d);
        self.blend_blocks(buf, &mut out); buf.copy_from_slice(&out); self.work_d = out;
    }
    pub fn apply_into(&mut self, secant: &SignedSecantMetric, w: &[f64], out: &mut [f64]) { out.copy_from_slice(w); self.apply_in_place(secant, out); }
    pub fn apply(&self, secant: &SignedSecantMetric, w: &[f64]) -> Vec<f64> {
        let mut out = secant.apply(w); if !self.shapes.is_empty() { self.blend_blocks(w, &mut out); } out
    }
    pub fn kinetic_energy_buf(&mut self, secant: &SignedSecantMetric, p: &[f64], c_speed: f64, buf: &mut [f64]) -> f64 {
        if pairwise_l2_sq(p) <= 0.0 { return 0.0; }
        self.apply_into(secant, p, buf);
        pairwise_dot(p, buf).max(0.0) / (relativistic_kinetic(pairwise_l2_sq(buf), c_speed).0 + 1.0)
    }
    pub fn transport_relativistic_buf(&mut self, secant: &SignedSecantMetric, p: &mut [f64], k_old: f64, c_speed: f64, mantissa_bits: u32, buf: &mut [f64]) {
        if k_old <= u_mach_for_bits(mantissa_bits) { return; }
        self.apply_into(secant, p, buf);
        let sc = relativistic_scale_factor(k_old, pairwise_dot(p, buf).max(0.0), pairwise_l2_sq(buf), c_speed);
        if sc.is_finite() && sc > 0.0 { for pi in p.iter_mut() { *pi *= sc; } }
    }
    pub fn spectral_sam_perturbation(&self, secant: &SignedSecantMetric, grad: &[f64], dt: f64, c_speed: f64, tau_glass: f64) -> Vec<f64> {
        if tau_glass <= 0.0 { return vec![0.0; grad.len()]; }
        let bg = self.apply(secant, grad);
        let (gamma, _) = relativistic_kinetic(pairwise_l2_sq(&bg), c_speed);
        bg.into_iter().map(|v| tau_glass * dt * v / gamma).collect()
    }
}
