//! Gap 8 + Zero-alloc Blue-scaled fused Secant Thermodynamics ([1e-300, 1e300] safe).

use crate::numerics::{pairwise_dot, pairwise_l2_sq, scale_covariant_eps, u_mach_for_bits};

const LEAF_BLOCK: usize = 64;

/// Dimensionless invariants extracted from a single fused (s_t, g_{t-1}, g_t) pass.
#[derive(Debug, Clone, Copy)]
pub struct SecantMetrics {
    pub s_norm_sq: f64, pub y_norm_sq: f64, pub sy: f64, pub g_prev_sq: f64,
    pub g_curr_sq: f64, pub gg_dot: f64, pub gs_prev: f64,
    pub rayleigh_lambda: f64, pub bb2_lambda: f64, pub lipschitz_lt: f64,
    pub eigen_defect_sq: f64, pub chaos_chi: f64, pub progress_rho: f64,
    pub cubic_l3: f64, pub rayleigh_cos: f64, pub grad_align_cos: f64, pub grad_ratio: f64,
}

#[inline]
fn neumaier_acc(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if t.is_finite() { *comp += if sum.abs() >= x.abs() { (*sum - t) + x } else { (x - t) + *sum }; }
    *sum = t;
}

/// Blue-scaled fused 64-elem pass computing scaled 7 dots + max-abs scales [ms, my, mgp, mgc].
fn fused_secant_accum(s: &[f64], y_opt: Option<&[f64]>, gp: &[f64], gc: &[f64]) -> ([f64; 7], [f64; 4]) {
    let (mut ms, mut my, mut mgp, mut mgc) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..s.len() {
        let (si, gpi, gci) = (s[i], gp[i], gc[i]);
        let yi = match y_opt { Some(y) => y[i], None => gci - gpi };
        ms = ms.max(si.abs()); my = my.max(yi.abs()); mgp = mgp.max(gpi.abs()); mgc = mgc.max(gci.abs());
    }
    let scale = |m: f64| if m.is_finite() && (m > 1.0e150 || (m > 0.0 && m < 1.0e-150)) { m.max(f64::MIN_POSITIVE) } else { 1.0 };
    let (sc_s, sc_y, sc_gp, sc_gc) = (scale(ms), scale(my), scale(mgp), scale(mgc));
    let (is, iy, igp, igc) = (1.0 / sc_s, 1.0 / sc_y, 1.0 / sc_gp, 1.0 / sc_gc);
    let (mut sum, mut comp, mut idx) = ([0.0_f64; 7], [0.0_f64; 7], 0);
    while idx < s.len() {
        let hi = (idx + LEAF_BLOCK).min(s.len());
        let mut blk = [0.0_f64; 7];
        for i in idx..hi {
            let (si, gpi, gci) = (s[i] * is, gp[i] * igp, gc[i] * igc);
            let yi = match y_opt { Some(y) => y[i] * iy, None => (gc[i] - gp[i]) * iy };
            blk[0] += si * si; blk[1] += yi * yi; blk[2] += si * yi;
            blk[3] += gpi * gpi; blk[4] += gci * gci; blk[5] += gpi * gci; blk[6] += gpi * si;
        }
        for k in 0..7 { neumaier_acc(&mut sum[k], &mut comp[k], blk[k]); }
        idx = hi;
    }
    (core::array::from_fn(|k| sum[k] + comp[k]), [sc_s, sc_y, sc_gp, sc_gc])
}

fn build_metrics(acc: [f64; 7], sc: [f64; 4], df: f64, eta: f64, mantissa_bits: u32) -> SecantMetrics {
    let u = u_mach_for_bits(mantissa_bits);
    let [s2, y2, sy_u, gp2, gc2, gg_u, gs_u] = acc;
    let [ms, my, mgp, mgc] = sc;
    let (s_norm_sq, y_norm_sq, sy) = ((s2 * ms) * ms, (y2 * my) * my, (sy_u * ms) * my);
    let (g_prev_sq, g_curr_sq, gg_dot, gs_prev) = ((gp2 * mgp) * mgp, (gc2 * mgc) * mgc, (gg_u * mgp) * mgc, (gs_u * mgp) * ms);
    let ext_s = ms > 1.0e150 || (ms > 0.0 && ms < 1.0e-150);
    let s_ok = s2 > scale_covariant_eps(s2, u) && ms.is_finite() && (ext_s || s_norm_sq > scale_covariant_eps(s_norm_sq, u));
    let sy_ok = sy_u.abs() > scale_covariant_eps(sy_u.abs(), u) && (ext_s || sy.abs() > scale_covariant_eps(sy.abs(), u));
    let ext_g = mgp > 1.0e150 || (mgp > 0.0 && mgp < 1.0e-150);
    let gp_ok = gp2 > scale_covariant_eps(gp2, u) && (ext_g || g_prev_sq > scale_covariant_eps(g_prev_sq, u));
    let ratio_ym = my / ms;
    let rayleigh_lambda = if s_ok { (sy_u / s2) * ratio_ym } else { 0.0 };
    let bb2_lambda = if sy_ok { (y2 / sy_u) * ratio_ym } else { 0.0 };
    let lipschitz_lt = if s_ok { (y2 / s2).max(0.0).sqrt() * ratio_ym } else { 0.0 };
    let y_over_s = if s_ok { (y2 / s2) * ratio_ym * ratio_ym } else { 0.0 };
    let eigen_defect_sq = (y_over_s - rayleigh_lambda * rayleigh_lambda).max(0.0);
    let chaos_chi = 1.0 - eta * rayleigh_lambda;
    let quad_pred = -gs_prev - 0.5 * sy;
    let pred_eps = scale_covariant_eps(quad_pred.abs() + df.abs(), u);
    let progress_rho = if quad_pred.is_finite() && quad_pred.abs() > pred_eps { -df / quad_pred } else if df < 0.0 { 1.0 } else { 0.0 };
    let s_nrm = s2.max(0.0).sqrt() * ms;
    let cubic_l3 = if s_ok && s_nrm > u { 2.0 * eigen_defect_sq.sqrt() / s_nrm } else { 0.0 };
    let sy_den = (s2 * y2).max(0.0).sqrt();
    let rayleigh_cos = if s_ok && sy_den > scale_covariant_eps(sy_den, u) { (sy_u / sy_den).clamp(-1.0, 1.0) } else { 0.0 };
    let gg_den = (gp2 * gc2).max(0.0).sqrt();
    let grad_align_cos = if gp_ok && gg_den > scale_covariant_eps(gg_den, u) { (gg_u / gg_den).clamp(-1.0, 1.0) } else { 0.0 };
    let grad_ratio = if gp_ok { (gc2 / gp2).max(0.0).sqrt() * (mgc / mgp) } else { 1.0 };
    SecantMetrics {
        s_norm_sq, y_norm_sq, sy, g_prev_sq, g_curr_sq, gg_dot, gs_prev, rayleigh_lambda, bb2_lambda,
        lipschitz_lt, eigen_defect_sq, chaos_chi, progress_rho, cubic_l3, rayleigh_cos, grad_align_cos, grad_ratio,
    }
}

/// Zero-alloc fused metrics computing y_i = g_curr[i] - g_prev[i] on the fly in registers.
pub fn compute_secant_metrics_diff(
    s: &[f64], g_prev: &[f64], g_curr: &[f64], df: f64, eta: f64, mantissa_bits: u32,
) -> SecantMetrics {
    assert!(s.len() == g_prev.len() && s.len() == g_curr.len());
    let (acc, sc) = fused_secant_accum(s, None, g_prev, g_curr);
    build_metrics(acc, sc, df, eta, mantissa_bits)
}

/// Computes all 7 fused scalars, BB1/BB2 curvatures, and Lipschitz L_t = ||y||/||s|| in ONE pass.
pub fn compute_secant_metrics(
    s: &[f64], y: &[f64], g_prev: &[f64], g_curr: &[f64], df: f64, eta: f64, mantissa_bits: u32,
) -> SecantMetrics {
    assert!(s.len() == y.len() && s.len() == g_prev.len() && s.len() == g_curr.len());
    let (acc, sc) = fused_secant_accum(s, Some(y), g_prev, g_curr);
    build_metrics(acc, sc, df, eta, mantissa_bits)
}

/// Free k-dimensional orthonormal Ritz basis updated from secant steps in O(k*d) memory.
#[derive(Debug, Clone)]
pub struct FreeRitzBasis { pub rank: usize, pub vectors: Vec<Vec<f64>>, pub ritz_diag: Vec<f64> }

impl FreeRitzBasis {
    pub fn new(rank: usize) -> Self { Self { rank: rank.max(1), vectors: Vec::new(), ritz_diag: Vec::new() } }

    pub fn push_secant(&mut self, s: &[f64], rayleigh: f64, mantissa_bits: u32) {
        let u = u_mach_for_bits(mantissa_bits);
        let orig_norm = pairwise_l2_sq(s).sqrt();
        if !orig_norm.is_finite() || orig_norm <= u { return; }
        let mut v = s.to_vec();
        for q in &self.vectors {
            let proj = pairwise_dot(q, &v);
            for (vi, &qi) in v.iter_mut().zip(q.iter()) { *vi -= proj * qi; }
        }
        let norm = pairwise_l2_sq(&v).sqrt();
        if !norm.is_finite() || norm <= orig_norm * u.sqrt() { return; }
        for vi in &mut v { *vi /= norm; }
        if self.vectors.len() >= self.rank { self.vectors.remove(0); self.ritz_diag.remove(0); }
        self.vectors.push(v);
        self.ritz_diag.push(rayleigh);
    }
}
