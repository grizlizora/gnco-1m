//! Zero-alloc non-normal EP3 guard, Eberlein departure, Clifford momentum rotor & MAD-ACI.

use crate::numerics::pairwise_l2_norm;

/// Scale-invariant Eberlein non-normality ||[A, A^T]||_F / ||A||_F^2 (safe to 1e+-200).
#[allow(clippy::needless_range_loop)]
pub fn eberlein_non_normality_3x3(a: &[[f64; 3]; 3]) -> f64 {
    let mut max_abs = 0.0_f64;
    for row in a { for &v in row { if !v.is_finite() { return 0.0; } max_abs = max_abs.max(v.abs()); } }
    if max_abs <= 0.0 { return 0.0; }
    let (inv, mut s, mut fro_sq, mut comm_sq) = (1.0 / max_abs, [[0.0_f64; 3]; 3], 0.0_f64, 0.0_f64);
    for i in 0..3 { for j in 0..3 { s[i][j] = a[i][j] * inv; fro_sq += s[i][j] * s[i][j]; } }
    if fro_sq <= f64::MIN_POSITIVE { return 0.0; }
    for i in 0..3 {
        for j in 0..3 {
            let (mut sst, mut sts) = (0.0_f64, 0.0_f64);
            for k in 0..3 { sst += s[i][k] * s[j][k]; sts += s[k][i] * s[k][j]; }
            comm_sq += (sst - sts) * (sst - sts);
        }
    }
    (comm_sq.sqrt() / fro_sq).max(0.0)
}

/// 36-byte stack ring computing normalized 3-vector Gram volume Delta_3 in [0, 1].
#[derive(Debug, Clone, Default)]
pub struct Ep3Guard { ring: [[f32; 3]; 3], head: usize, count: usize }

impl Ep3Guard {
    pub fn new() -> Self { Self::default() }

    #[allow(clippy::needless_range_loop)]
    pub fn push_and_volume(&mut self, v: [f64; 3]) -> f64 {
        let mut ma = 0.0_f64;
        for &x in &v { if !x.is_finite() { return 0.0; } ma = ma.max(x.abs()); }
        let inv = if ma > 0.0 { 1.0 / ma } else { 0.0 };
        self.ring[self.head] = [(v[0] * inv) as f32, (v[1] * inv) as f32, (v[2] * inv) as f32];
        self.head = (self.head + 1) % 3;
        self.count = (self.count + 1).min(3);
        if self.count < 3 { return 1.0; }
        let mut g = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in i..3 {
                let d = (0..3).map(|k| (self.ring[i][k] as f64) * (self.ring[j][k] as f64)).sum();
                g[i][j] = d; g[j][i] = d;
            }
        }
        let tr3 = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
        if !tr3.is_finite() || tr3 <= f64::MIN_POSITIVE { return 0.0; }
        let det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
            - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
            + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
        (det.abs() / (tr3 * tr3 * tr3)).clamp(0.0, 1.0)
    }
}

/// Norm-preserving 2D Clifford rotor in span(p, -g); preserves ||p||_2 to <1e-12 & (d-2) perp.
pub fn clifford_rotate_momentum(p: &mut [f64], neg_g: &[f64], max_angle: f64) -> f64 {
    if p.len() != neg_g.len() || p.is_empty() || !max_angle.is_finite() || max_angle <= 0.0 { return 0.0; }
    let (p_n, g_n) = (pairwise_l2_norm(p), pairwise_l2_norm(neg_g));
    if !p_n.is_finite() || !g_n.is_finite() || p_n <= f64::MIN_POSITIVE || g_n <= f64::MIN_POSITIVE { return 0.0; }
    let (inv_p, inv_g, mut cos_phi) = (1.0 / p_n, 1.0 / g_n, 0.0_f64);
    for (&pi, &gi) in p.iter().zip(neg_g.iter()) { cos_phi += (pi * inv_p) * (gi * inv_g); }
    cos_phi = cos_phi.clamp(-1.0, 1.0);
    let theta = cos_phi.acos().min(max_angle);
    if theta <= 1e-15 { return 0.0; }
    let mut perp_sq = 0.0_f64;
    for (&pi, &gi) in p.iter().zip(neg_g.iter()) {
        let d = gi * inv_g - cos_phi * (pi * inv_p);
        perp_sq += d * d;
    }
    let perp_n = perp_sq.sqrt();
    if !perp_n.is_finite() || perp_n <= 1e-14 { return 0.0; }
    let (ct, st) = (theta.cos(), theta.sin());
    let (alpha, beta) = (ct - st * cos_phi / perp_n, (st / perp_n) * (p_n / g_n));
    for (pi, &gi) in p.iter_mut().zip(neg_g.iter()) { *pi = alpha * *pi + beta * gi; }
    theta
}

/// C^2-smooth quintic switch 1 - 10u^3 + 15u^4 - 6u^5 (s' = s'' = 0 at u in {0, 1}).
pub fn quintic_c2_switch(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    1.0 - (t * t * t) * (10.0 + t * (-15.0 + 6.0 * t))
}

fn sorted_median(buf: &mut [f64]) -> f64 {
    buf.sort_by(f64::total_cmp);
    let n = buf.len();
    if n % 2 == 1 { buf[n / 2] } else { 0.5 * (buf[n / 2 - 1] + buf[n / 2]) }
}

/// Stack-only [f64; 32] MAD-normalized Adaptive Conformal Inference tracker (outlier-immune).
#[derive(Debug, Clone)]
pub struct RobustMadAci {
    ring: [f64; 32], len: usize, head: usize, pub alpha: f64, target_alpha: f64, gamma: f64,
}

impl RobustMadAci {
    pub fn new(target_alpha: f64, gamma: f64) -> Self {
        let ta = target_alpha.clamp(0.005, 0.5);
        Self { ring: [0.0; 32], len: 0, head: 0, alpha: ta, target_alpha: ta, gamma: gamma.max(0.0) }
    }

    pub fn mad_scale(&self) -> (f64, f64) {
        if self.len == 0 { return (0.0, 0.0); }
        let (mut buf, mut dev) = ([0.0_f64; 32], [0.0_f64; 32]);
        buf[..self.len].copy_from_slice(&self.ring[..self.len]);
        let med = sorted_median(&mut buf[..self.len]);
        for i in 0..self.len { dev[i] = (buf[i] - med).abs(); }
        (med, sorted_median(&mut dev[..self.len]))
    }

    pub fn observe(&mut self, score: f64) -> (f64, bool) {
        if !score.is_finite() {
            self.alpha = (self.alpha + self.gamma * (self.target_alpha - 1.0)).clamp(0.005, 0.5);
            return (self.alpha, true);
        }
        let mut miscovered = false;
        if self.len >= 4 {
            let (med, mad) = self.mad_scale();
            let s_mad = (1.4826 * mad).max(1e-12);
            let mut buf = [0.0_f64; 32];
            buf[..self.len].copy_from_slice(&self.ring[..self.len]);
            buf[..self.len].sort_by(f64::total_cmp);
            let qi = (((1.0 - self.alpha) * (self.len - 1) as f64).floor() as usize).min(self.len - 1);
            miscovered = ((score - med) / s_mad) > ((buf[qi] - med) / s_mad);
            let err = if miscovered { 1.0 } else { 0.0 };
            self.alpha = (self.alpha + self.gamma * (self.target_alpha - err)).clamp(0.005, 0.5);
        }
        self.ring[self.head] = score;
        self.head = (self.head + 1) % 32;
        self.len = (self.len + 1).min(32);
        (self.alpha, miscovered)
    }
}
