//! Stack-only zero-heap exact power-of-2 Gram preconditioning, Jacobi eigh, Cholesky & MP knee.

pub use crate::gram_cache::{gram_cache_probe, gram_cache_update};

/// Exact IEEE-754 binary exponent of |x| (subnormal 2^64 shift, zero mantissa rounding loss).
pub fn power_of_two_exp(x: f64) -> i32 {
    if !x.is_finite() || x == 0.0 { return 0; }
    let ax = x.abs();
    if ax < f64::MIN_POSITIVE { ((((ax * f64::from_bits(0x43F0_0000_0000_0000)).to_bits() >> 52) & 0x7FF) as i32) - 1087 }
    else { (((ax.to_bits() >> 52) & 0x7FF) as i32) - 1023 }
}

/// Exact power-of-2 scaling x * 2^exp with split shift & O(1) early exit on 0/non-finite.
pub fn scale_pow2(x: f64, exp: i32) -> f64 {
    if !x.is_finite() || x == 0.0 || exp == 0 { return x; }
    let (mut v, mut rem) = (x, exp);
    while rem > 1020 { v *= f64::from_bits(2043_u64 << 52); rem -= 1020; if v == 0.0 || !v.is_finite() { return v; } }
    while rem < -1020 { v *= f64::from_bits(3_u64 << 52); rem += 1020; if v == 0.0 || !v.is_finite() { return v; } }
    v * f64::from_bits(((rem + 1023) as u64) << 52)
}

/// Symmetric diagonal power-of-2 preconditioning: G_ij <- 2^{-e_i} G_ij 2^{-e_j}.
pub fn precondition_gram_pow2<const N: usize>(g: &mut [[f64; N]; N], m: usize) -> [i32; N] {
    let (k, mut exps) = (m.min(N), [0_i32; N]);
    for i in 0..k {
        let d = g[i][i].abs();
        exps[i] = if d > 0.0 && d.is_finite() { power_of_two_exp(d).div_euclid(2) } else { 0 };
    }
    for (i, row) in g.iter_mut().enumerate().take(k) {
        for (j, cell) in row.iter_mut().enumerate().take(k) { *cell = scale_pow2(*cell, -(exps[i] + exps[j])); }
    }
    exps
}

/// Stack-only cyclic Jacobi symmetric eigensolver (<= 24 sweeps, ascending eigenvalues).
#[allow(clippy::needless_range_loop)]
pub fn jacobi_eigh_sym<const N: usize>(mut a: [[f64; N]; N], m: usize) -> ([f64; N], [[f64; N]; N]) {
    let (k, mut v) = (m.min(N), [[0.0_f64; N]; N]);
    for i in 0..k {
        v[i][i] = 1.0;
        for j in (i + 1)..k { let sym = 0.5 * (a[i][j] + a[j][i]); a[i][j] = sym; a[j][i] = sym; }
    }
    for _sweep in 0..24 {
        let (mut max_off, mut diag_sc) = (0.0_f64, f64::MIN_POSITIVE);
        for i in 0..k { diag_sc = diag_sc.max(a[i][i].abs()); for j in (i + 1)..k { max_off = max_off.max(a[i][j].abs()); } }
        if max_off <= 1e-15 * diag_sc { break; }
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p][q];
                if apq.abs() <= 1e-15 * (a[p][p].abs() + a[q][q].abs()).max(f64::MIN_POSITIVE) { continue; }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let (c, s) = (1.0 / (1.0 + t * t).sqrt(), t / (1.0 + t * t).sqrt());
                a[p][p] -= t * apq; a[q][q] += t * apq; a[p][q] = 0.0; a[q][p] = 0.0;
                for r in 0..k {
                    if r != p && r != q {
                        let (arp, arq) = (a[r][p], a[r][q]);
                        a[r][p] = c * arp - s * arq; a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq; a[q][r] = a[r][q];
                    }
                    let (vrp, vrq) = (v[r][p], v[r][q]);
                    v[r][p] = c * vrp - s * vrq; v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut evals = [0.0_f64; N];
    for i in 0..k { evals[i] = a[i][i]; }
    for i in 0..k {
        let mut min_j = i;
        for j in (i + 1)..k { if evals[j] < evals[min_j] { min_j = j; } }
        if min_j != i { evals.swap(i, min_j); for row in v.iter_mut().take(k) { row.swap(i, min_j); } }
    }
    (evals, v)
}

/// Stack-only Cholesky pivot check detecting 3+ vector collinearity after pow2 preconditioning.
#[allow(clippy::needless_range_loop)]
pub fn check_gram_full_rank<const N: usize>(g: &[[f64; N]; N], m: usize, min_pivot: f64) -> bool {
    let k = m.min(N);
    if k == 0 { return true; }
    let mut w = *g;
    precondition_gram_pow2(&mut w, k);
    for j in 0..k {
        let (orig_d, mut diag) = (w[j][j], w[j][j]);
        for p in 0..j { diag -= w[j][p] * w[j][p]; }
        if !diag.is_finite() || diag <= min_pivot.max(0.0) * orig_d.max(f64::MIN_POSITIVE) { return false; }
        let ljj = diag.sqrt();
        w[j][j] = ljj;
        for i in (j + 1)..k {
            let mut s = w[i][j];
            for p in 0..j { s -= w[i][p] * w[j][p]; }
            w[i][j] = s / ljj;
        }
    }
    true
}

/// Combines median-bulk Marchenko-Pastur threshold with scale-free chord knee-point.
pub fn marchenko_pastur_knee_rank(eigs_desc: &[f64], dim: usize, n_samples: usize) -> usize {
    let k = eigs_desc.len();
    if k <= 1 { return k; }
    let q = (dim.max(1) as f64) / (n_samples.max(1) as f64);
    let mp_edge = 1.25 * eigs_desc[k / 2].max(0.0) * (1.0 + q.sqrt()).powi(2);
    let mp_rank = eigs_desc.iter().take_while(|&&v| v.is_finite() && v > mp_edge).count();
    if mp_rank == 0 { return 1; }
    let (y0, yn) = (eigs_desc[0], eigs_desc[k - 1]);
    let (span, mut best_i, mut best_d) = ((y0 - yn).max(f64::MIN_POSITIVE), 0usize, f64::NEG_INFINITY);
    for (i, &ev) in eigs_desc.iter().enumerate() {
        let d = 1.0 - (i as f64) / ((k - 1) as f64) - (ev - yn) / span;
        if d > best_d { best_d = d; best_i = i; }
    }
    mp_rank.min(best_i.clamp(1, k)).clamp(1, k)
}
