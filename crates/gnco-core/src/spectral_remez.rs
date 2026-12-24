//! Fused single-Gram tau_mat & parameter-free Degree-3 Remez Polar-Express.

use crate::numerics::u_mach_for_bits;
pub use crate::spectral_ops::{blend_2d_block, gram_pp_t, matmul, matmul_into, orient_block, unorient_block};

/// Precomputed oriented scaled block + Gram matrix A0 = M M^T + tau_mat (computed ONCE per block).
pub struct BlockGram {
    pub mat: Vec<f64>, pub a0: Vec<f64>, pub p: usize, pub q: usize,
    pub tr: bool, pub max_abs: f64, pub tr_a: f64, pub tr_a2: f64, pub tau_mat: f64,
}

/// Fused single-pass orientation, Gram A0 = M M^T, and tau_mat in [0, 1] (zero duplicate Gram).
pub fn block_gram_and_tau(block: &[f64], rows: usize, cols: usize, mantissa_bits: u32) -> Option<BlockGram> {
    if rows == 0 || cols == 0 || block.len() != rows * cols || !block.iter().all(|v| v.is_finite()) { return None; }
    let u = u_mach_for_bits(mantissa_bits);
    let max_abs = block.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !max_abs.is_finite() || max_abs <= u { return None; }
    let scaled: Vec<f64> = block.iter().map(|&v| v / max_abs).collect();
    let (mat, p, q, tr) = orient_block(&scaled, rows, cols);
    let a0 = gram_pp_t(&mat, p, q);
    let (mut tr_a, mut tr_a2, mut diag_sq) = (0.0, 0.0, 0.0);
    for i in 0..p {
        let d = a0[i * p + i];
        tr_a += d; diag_sq += d * d;
        for j in 0..p { tr_a2 += a0[i * p + j] * a0[i * p + j]; }
    }
    if !tr_a.is_finite() || !tr_a2.is_finite() || tr_a <= u || tr_a2 <= u { return None; }
    let tau_mat = if rows < 2 || cols < 2 { 0.0 } else {
        let pf = p as f64;
        let phi_rank = ((pf / (pf - 1.0)) * (1.0 - tr_a2 / (tr_a * tr_a))).clamp(0.0, 1.0);
        let phi_aniso = (1.0 - (tr_a * tr_a) / (pf * tr_a2)).max(0.0).sqrt();
        let phi_coup = (1.0 - diag_sq / tr_a2).max(0.0).sqrt();
        (phi_rank * phi_aniso * phi_coup).cbrt().clamp(0.0, 1.0)
    };
    Some(BlockGram { mat, a0, p, q, tr, max_abs, tr_a, tr_a2, tau_mat })
}

pub fn matrix_structure_tau(block: &[f64], rows: usize, cols: usize, mantissa_bits: u32) -> f64 {
    block_gram_and_tau(block, rows, cols, mantissa_bits).map_or(0.0, |g| g.tau_mat)
}

/// Degree-3 Remez Polar-Express reusing precomputed `BlockGram` (zero redundant Gram).
pub fn polar_express_from_gram(g: &BlockGram, tau_noise: f64, mantissa_bits: u32) -> (Vec<f64>, Vec<f64>, usize) {
    let (u, p, q) = (u_mach_for_bits(mantissa_bits), g.p, g.q);
    let n1 = (0..q).map(|j| (0..p).map(|i| g.mat[i * q + j].abs()).sum::<f64>()).fold(0.0_f64, f64::max);
    let ninf = (0..p).map(|i| (0..q).map(|j| g.mat[i * q + j].abs()).sum::<f64>()).fold(0.0_f64, f64::max);
    let ainf = (0..p).map(|i| (0..p).map(|j| g.a0[i * p + j].abs()).sum::<f64>()).fold(0.0_f64, f64::max);
    let sig_bar = g.tr_a.sqrt().min((n1 * ninf).sqrt()).min(g.tr_a2.powf(0.25)).min(ainf.sqrt()).max(u);
    if !sig_bar.is_finite() || sig_bar <= u { return (vec![0.0; p * q], vec![0.0; p * p], 0); }
    let l0 = u.sqrt().max(tau_noise.clamp(0.0, 1.0) / (p as f64).sqrt()).min(1.0 - u);
    let (mut lk, mut uk) = (l0, (1.0 + l0 * l0).sqrt());
    let tol = u.sqrt().max(0.5 * tau_noise.clamp(0.0, 1.0));
    let k_max = ((1.0 / l0).log2().ceil() as usize) + ((-u.log2()).log2().ceil() as usize);
    let (mut yk, mut zk, mut ck, mut tmp, mut nxt) = (
        vec![0.0_f64; p * p], vec![0.0_f64; p * p], vec![0.0_f64; p * p], vec![0.0_f64; p * p], vec![0.0_f64; p * p],
    );
    let inv_s2 = 1.0 / (sig_bar * sig_bar);
    for i in 0..p {
        zk[i * p + i] = 1.0;
        for j in 0..p { yk[i * p + j] = g.a0[i * p + j] * inv_s2 + if i == j { l0 * l0 } else { 0.0 }; }
    }
    let mut iters = 0usize;
    for k in 0..k_max.max(1) {
        let err_sq: f64 = yk.iter().enumerate().map(|(idx, &v)| { let d = v - if idx / p == idx % p { 1.0 } else { 0.0 }; d * d }).sum();
        if (err_sq / (p as f64)).sqrt() <= tol || (uk - lk) <= u { break; }
        let s2 = lk * lk + lk * uk + uk * uk;
        let xs = (s2 / 3.0).sqrt();
        let dk = (2.0 / 3.0) * xs + (lk * uk * (lk + uk)) / s2;
        let (ak, bk) = (2.0 / dk, -2.0 / (dk * s2));
        for i in 0..p { for j in 0..p { ck[i * p + j] = (if i == j { ak } else { 0.0 }) + bk * yk[i * p + j]; } }
        matmul_into(&ck, &zk, p, p, p, &mut nxt); core::mem::swap(&mut zk, &mut nxt);
        matmul_into(&ck, &yk, p, p, p, &mut tmp);
        matmul_into(&tmp, &ck, p, p, p, &mut yk);
        lk = ak * lk + bk * lk * lk * lk; uk = ak * xs + bk * xs * xs * xs; iters = k + 1;
    }
    let mut m_sc: Vec<f64> = zk.into_iter().map(|v| v / sig_bar).collect();
    for i in 0..p { for j in (i + 1)..p { let avg = 0.5 * (m_sc[i * p + j] + m_sc[j * p + i]); m_sc[i * p + j] = avg; m_sc[j * p + i] = avg; } }
    let q_mat = matmul(&m_sc, &g.mat, p, p, q);
    let m_op: Vec<f64> = m_sc.into_iter().map(|v| v / g.max_abs).collect();
    (unorient_block(&q_mat, p, q, g.tr), m_op, iters)
}

pub fn polar_express_remez3(
    block: &[f64], rows: usize, cols: usize, tau_noise: f64, mantissa_bits: u32,
) -> (Vec<f64>, Vec<f64>, usize) {
    let p_dim = rows.min(cols);
    match block_gram_and_tau(block, rows, cols, mantissa_bits) {
        Some(g) => polar_express_from_gram(&g, tau_noise, mantissa_bits),
        None => (vec![0.0; rows * cols], vec![0.0; p_dim * p_dim], 0),
    }
}
