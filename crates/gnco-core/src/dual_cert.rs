//! Gap 1: O(d) Weyl-Anderson SDD(w) + Temple-Kato + superadditive gauge-coupled dual certificate.

use crate::numerics::{pairwise_sum, scale_covariant_eps, u_mach_for_bits};

/// Certified global lower bound with honest floating-point uncertainty margin.
#[derive(Debug, Clone, Copy)]
pub struct DualCertOutput {
    pub lower_bound: f64,
    pub primal_value: f64,
    pub duality_gap: f64,
    pub fp_margin: f64,
    pub certified: bool,
}

/// Weyl-Anderson + Scaled Diagonal Dominance mu_SDD(w) = min_i (d_i - r_i(w) / w_i) - ||U_G V_G^T||.
pub fn sdd_lower_eigenbound(
    diag: &[f64], offdiag_weighted_row_sum: &[f64], weights: &[f64], lowrank_uv_norm: f64,
) -> f64 {
    if diag.is_empty() || diag.len() != offdiag_weighted_row_sum.len() || diag.len() != weights.len() || !lowrank_uv_norm.is_finite() {
        return f64::NEG_INFINITY;
    }
    let u = u_mach_for_bits(53);
    let mut mu = f64::INFINITY;
    for ((&d_i, &r_i), &w_i) in diag.iter().zip(offdiag_weighted_row_sum.iter()).zip(weights.iter()) {
        if !d_i.is_finite() || !r_i.is_finite() || !w_i.is_finite() || w_i <= u { return f64::NEG_INFINITY; }
        mu = mu.min(d_i - r_i.abs() / w_i);
    }
    mu - lowrank_uv_norm.abs()
}

/// Temple-Kato lower bound refinement when gap_mu2 > rayleigh.
pub fn temple_kato_lower(rayleigh: f64, residual_sq: f64, gap_mu2: f64) -> f64 {
    if !rayleigh.is_finite() || !residual_sq.is_finite() || !gap_mu2.is_finite() { return f64::NEG_INFINITY; }
    if gap_mu2 > rayleigh && residual_sq >= 0.0 { rayleigh - residual_sq / (gap_mu2 - rayleigh) } else { rayleigh }
}

/// Solves monotone cubic delta^2 * (delta - a) = c * b^2 with scale normalization (1e200 safe).
fn solve_optimal_gauge_delta(a: f64, b: f64, c: f64, u: f64) -> f64 {
    let base = a.max(0.0);
    if c <= 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() || !c.is_finite() { return base; }
    let rhs_cbrt = c.cbrt() * b.abs().powf(2.0 / 3.0);
    let sc = a.abs().max(rhs_cbrt).max(u);
    let (a_s, r_s) = (a / sc, rhs_cbrt / sc);
    let rhs_s = r_s * r_s * r_s;
    let base_s = a_s.max(0.0);
    let floor_eps = scale_covariant_eps(base_s + r_s, u);
    let mut d = base_s + r_s.max(floor_eps);
    for _ in 0..32 {
        let f = d * d * (d - a_s) - rhs_s;
        let df = 3.0 * d * d - 2.0 * a_s * d;
        if df.abs() <= scale_covariant_eps(d * d, u) { break; }
        let next = (d - f / df).max(base_s + floor_eps);
        if (next - d).abs() <= 4.0 * u * next.abs().max(floor_eps) { d = next; break; }
        d = next;
    }
    d * sc
}

/// Superadditive "2+2=5" gauge-coupled lower bound for f(x) = sum_i (a_i x_i^2/2 + b_i x_i + c_i x_i^4/4).
pub fn gauge_coupled_lower_bound(
    quad_diag: &[f64], linear_b: &[f64], quartic_c: &[f64], primal_value: f64, mantissa_bits: u32,
) -> DualCertOutput {
    let n = quad_diag.len();
    let u = u_mach_for_bits(mantissa_bits);
    let mut feasible = n > 0 && linear_b.len() == n && quartic_c.len() == n && primal_value.is_finite();
    let (mut terms, mut abs_terms) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        if !feasible { break; }
        let (a, b, c) = (quad_diag[i], linear_b[i], quartic_c[i]);
        if !a.is_finite() || !b.is_finite() || !c.is_finite() || c < 0.0 || (c == 0.0 && a <= 0.0) {
            feasible = false; break;
        }
        let l_i = if c == 0.0 {
            -(b * b) / (2.0 * a)
        } else if b == 0.0 {
            let neg_a = (-a).max(0.0);
            -(neg_a * neg_a) / (4.0 * c)
        } else {
            let delta = solve_optimal_gauge_delta(a, b, c, u);
            -(b * b) / (2.0 * delta) - (delta - a).powi(2) / (4.0 * c)
        };
        if !l_i.is_finite() { feasible = false; break; }
        terms.push(l_i); abs_terms.push(l_i.abs());
    }
    if !feasible {
        return DualCertOutput {
            lower_bound: f64::NEG_INFINITY, primal_value,
            duality_gap: f64::INFINITY, fp_margin: f64::INFINITY, certified: false,
        };
    }
    let raw_lower = pairwise_sum(&terms);
    let scale_mag = (pairwise_sum(&abs_terms) + primal_value.abs()).max(u);
    let fp_margin = 4.0 * u * scale_mag;
    let lower_bound = raw_lower - fp_margin;
    let duality_gap = (primal_value - lower_bound).max(0.0);
    DualCertOutput {
        lower_bound, primal_value, duality_gap, fp_margin,
        certified: lower_bound.is_finite() && lower_bound <= primal_value + fp_margin,
    }
}

/// Tropical piecewise-nonconvex lower bound across K charts: L_hyb = min_k L_gauge^{(k)}.
pub fn tropical_chart_lower_bound(chart_bounds: &[f64]) -> f64 {
    if chart_bounds.is_empty() || chart_bounds.iter().any(|v| v.is_nan()) { return f64::NEG_INFINITY; }
    chart_bounds.iter().copied().fold(f64::INFINITY, f64::min)
}
