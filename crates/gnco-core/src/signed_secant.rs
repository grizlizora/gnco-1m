//! Zero-alloc O(md) SignedSecantMetric with Cached Gram-Diversity Eviction & Zhou-Gao-Dai ABB.

use crate::energy_math::{relativistic_kinetic, relativistic_scale_factor};
use crate::gram_exact::{gram_cache_probe, gram_cache_update};
use crate::numerics::{pairwise_dot, pairwise_l2_sq, u_mach_for_bits};

/// Ring buffer of m <= 6 curvature pairs with polar-damped Householder reflection on negative modes.
#[derive(Debug, Clone)]
pub struct SignedSecantMetric {
    pub max_rank: usize, pub s_buf: Vec<Vec<f64>>, pub y_buf: Vec<Vec<f64>>,
    pub rho_buf: Vec<f64>, pub gamma_0: f64, g_ss: [[f64; 8]; 8], s_norms: [f64; 8],
}

impl SignedSecantMetric {
    pub fn new(max_rank: usize) -> Self {
        Self {
            max_rank: max_rank.clamp(1, 8), s_buf: Vec::new(), y_buf: Vec::new(), rho_buf: Vec::new(),
            gamma_0: 1.0, g_ss: [[0.0; 8]; 8], s_norms: [0.0; 8],
        }
    }

    pub fn clear(&mut self) {
        self.s_buf.clear(); self.y_buf.clear(); self.rho_buf.clear();
        self.gamma_0 = 1.0; self.g_ss = [[0.0; 8]; 8]; self.s_norms = [0.0; 8];
    }
    pub fn memory_scalars(&self) -> usize {
        self.s_buf.iter().map(Vec::len).sum::<usize>() + self.y_buf.iter().map(Vec::len).sum::<usize>() + self.rho_buf.len()
    }

    /// Zero-alloc in-place two-loop recursion transforming `buf` -> B_t * buf with stack [f64; 8].
    pub fn apply_in_place(&self, buf: &mut [f64]) {
        let r = self.s_buf.len();
        if r == 0 { for bi in buf.iter_mut() { *bi *= self.gamma_0; } return; }
        let mut alphas = [0.0_f64; 8];
        for k in (0..r).rev() {
            let a = self.rho_buf[k] * pairwise_dot(&self.s_buf[k], buf);
            alphas[k] = a;
            for (bi, &yi) in buf.iter_mut().zip(self.y_buf[k].iter()) { *bi -= a * yi; }
        }
        for bi in buf.iter_mut() { *bi *= self.gamma_0; }
        for (k, &alpha_k) in alphas.iter().enumerate().take(r) {
            let coeff = alpha_k - self.rho_buf[k] * pairwise_dot(&self.y_buf[k], buf);
            for (bi, &si) in buf.iter_mut().zip(self.s_buf[k].iter()) { *bi += coeff * si; }
        }
    }
    pub fn apply_into(&self, w: &[f64], out: &mut [f64]) { out.copy_from_slice(w); self.apply_in_place(out); }
    pub fn apply(&self, w: &[f64]) -> Vec<f64> { let mut out = w.to_vec(); self.apply_in_place(&mut out); out }
    pub fn predictive_lambda(&self, s: &[f64], y: &[f64], mantissa_bits: u32) -> f64 {
        let s_sq = pairwise_l2_sq(s);
        if s_sq <= u_mach_for_bits(mantissa_bits) { 0.0 } else { pairwise_dot(s, &self.apply(y)) / s_sq }
    }
    pub fn push(&mut self, s: &[f64], y: &[f64], mantissa_bits: u32) -> bool { self.push_gated(s, y, 0.0, mantissa_bits) }
    pub fn push_gated(&mut self, s: &[f64], y: &[f64], tau_eff: f64, mantissa_bits: u32) -> bool { self.push_impl(s, y, None, tau_eff, mantissa_bits) }
    pub fn push_gated_diff(&mut self, s: &[f64], g_prev: &[f64], g_curr: &[f64], tau_eff: f64, mantissa_bits: u32) -> bool {
        self.push_impl(s, g_curr, Some(g_prev), tau_eff, mantissa_bits)
    }

    fn push_impl(&mut self, s: &[f64], y_or_gc: &[f64], gp_opt: Option<&[f64]>, tau_eff: f64, mantissa_bits: u32) -> bool {
        let u = u_mach_for_bits(mantissa_bits);
        let (mut ms, mut my) = (0.0_f64, 0.0_f64);
        for i in 0..s.len() {
            let yi = match gp_opt { Some(gp) => y_or_gc[i] - gp[i], None => y_or_gc[i] };
            ms = ms.max(s[i].abs()); my = my.max(yi.abs());
        }
        if !ms.is_finite() || !my.is_finite() || ms <= 0.0 || my <= 0.0 { return false; }
        let sc = |m: f64| if m > 1.0e150 || m < 1.0e-150 { m.max(f64::MIN_POSITIVE) } else { 1.0 };
        let (sc_s, sc_y) = (sc(ms), sc(my));
        let (is, iy, mut s2_u, mut y2_u, mut sy_u) = (1.0 / sc_s, 1.0 / sc_y, 0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..s.len() {
            let si = s[i] * is;
            let yi = match gp_opt { Some(gp) => (y_or_gc[i] - gp[i]) * iy, None => y_or_gc[i] * iy };
            s2_u += si * si; y2_u += yi * yi; sy_u += si * yi;
        }
        let denom_u = (s2_u * y2_u).sqrt();
        if !denom_u.is_finite() || denom_u <= u * u { return false; }
        let (s_sq, y_sq, sigma) = ((s2_u * sc_s) * sc_s, (y2_u * sc_y) * sc_y, (sy_u * sc_s) * sc_y);
        let s_norm = s2_u.sqrt() * sc_s;
        if !s_sq.is_finite() || !y_sq.is_finite() || s_sq <= u * u || y_sq <= u * u { return false; }
        let (cos_t, tau_c) = ((sy_u / denom_u).clamp(-1.0, 1.0), tau_eff.clamp(0.0, 1.0));
        if cos_t.abs() <= tau_c || !sigma.is_finite() || sigma.abs() <= f64::MIN_POSITIVE { return false; }
        let (a_s, a_y, sigma_tilde) = if cos_t > u.sqrt() {
            (0.0, 1.0, sigma)
        } else if -cos_t > u.powf(0.25) {
            let (lam, c2) = ((sy_u / s2_u) * (sc_y / sc_s), cos_t * cos_t);
            ((1.0 - c2) * lam.abs() - 2.0 * c2 * lam, c2, sigma.abs())
        } else { return false; };
        let yt_sq = a_s * a_s * s_sq + 2.0 * a_s * a_y * sigma + a_y * a_y * y_sq;
        if !yt_sq.is_finite() || !s_sq.is_finite() || sigma_tilde <= u * (s_sq * yt_sq).sqrt() || yt_sq <= u * u { return false; }
        let (old_len, g_diag) = (self.s_buf.len(), pairwise_l2_sq(s));
        let (dots, full_rank_ok, best_k) = gram_cache_probe(&self.g_ss, &self.s_norms, &self.s_buf, s, g_diag, s_norm, u);
        let evict_opt = if old_len >= self.max_rank || !full_rank_ok {
            Some(if (tau_c <= u.sqrt() || !full_rank_ok) && old_len > 1 { best_k } else { 0 })
        } else { None };
        let (mut s_slot, mut y_slot) = match evict_opt {
            Some(ev) => { self.rho_buf.remove(ev); (self.s_buf.remove(ev), self.y_buf.remove(ev)) }
            None => (vec![0.0_f64; s.len()], vec![0.0_f64; s.len()]),
        };
        gram_cache_update(&mut self.g_ss, &mut self.s_norms, old_len, evict_opt, &dots, g_diag, s_norm);
        s_slot.copy_from_slice(s);
        match gp_opt {
            None => for ((yi_o, &si), &yi) in y_slot.iter_mut().zip(s.iter()).zip(y_or_gc.iter()) { *yi_o = a_s * si + a_y * yi; },
            Some(gp) => for (((yi_o, &si), &gci), &gpi) in y_slot.iter_mut().zip(s.iter()).zip(y_or_gc.iter()).zip(gp.iter()) {
                *yi_o = a_s * si + a_y * (gci - gpi);
            },
        }
        self.s_buf.push(s_slot); self.y_buf.push(y_slot); self.rho_buf.push(1.0 / sigma_tilde);
        let (g_bb1, g_bb2) = ((s_sq / sigma_tilde).max(u), (sigma_tilde / yt_sq).max(u));
        self.gamma_0 = if tau_c <= u.sqrt() && cos_t * cos_t >= 0.5 { g_bb1 }
            else if tau_c <= u.sqrt() { g_bb2 }
            else { let wc = 0.5 * cos_t * cos_t * (1.0 - tau_c); (wc * g_bb1.ln() + (1.0 - wc) * g_bb2.ln()).exp().max(u) };
        true
    }

    pub fn kinetic_energy(&self, p: &[f64], c_speed: f64) -> f64 {
        let bp = self.apply(p);
        let q = pairwise_dot(p, &bp).max(0.0);
        q / (relativistic_kinetic(pairwise_l2_sq(&bp), c_speed).0 + 1.0)
    }

    pub fn transport_momentum_relativistic(&self, p: &mut [f64], k_old: f64, c_speed: f64, mantissa_bits: u32) {
        if k_old <= u_mach_for_bits(mantissa_bits) { return; }
        let bp = self.apply(p);
        let sc = relativistic_scale_factor(k_old, pairwise_dot(p, &bp).max(0.0), pairwise_l2_sq(&bp), c_speed);
        if sc.is_finite() && sc > 0.0 { for pi in p.iter_mut() { *pi *= sc; } }
    }

    pub fn transport_momentum(&self, p: &mut [f64], q_old: f64, mantissa_bits: u32) {
        let u = u_mach_for_bits(mantissa_bits);
        if q_old <= u { return; }
        let q_new = pairwise_dot(p, &self.apply(p));
        if q_new > u { let sc = (q_old / q_new).sqrt(); if sc.is_finite() && sc > 0.0 { for pi in p.iter_mut() { *pi *= sc; } } }
    }
}
