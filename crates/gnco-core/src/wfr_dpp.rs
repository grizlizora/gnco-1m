//! Gap 4: ESS-controlled beta_t, scale-invariant tangential DPP repulsion, and orthogonal WFR.

use crate::numerics::{box_muller, pairwise_dot, pairwise_l2_sq, u_mach_for_bits};

fn gibbs_weights_ess(energies: &[f64], beta: f64) -> (Vec<f64>, f64) {
    let e_min = energies.iter().copied().filter(|e| e.is_finite()).fold(f64::INFINITY, f64::min);
    if !e_min.is_finite() || !beta.is_finite() {
        let m = energies.len().max(1) as f64;
        return (vec![1.0 / m; energies.len()], m);
    }
    let mut w: Vec<f64> = energies.iter().map(|&e| if e.is_finite() { (-beta * (e - e_min)).exp() } else { 0.0 }).collect();
    let sum_w: f64 = w.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    for wi in &mut w { *wi /= sum_w; }
    let sum_sq: f64 = w.iter().map(|&wi| wi * wi).sum::<f64>().max(f64::MIN_POSITIVE);
    (w, 1.0 / sum_sq)
}

/// Solves unique root beta_t = Phi_t^{-1}(M^{1 - H_hat/2}) guaranteeing ESS_t >= sqrt(M).
pub fn solve_ess_beta(energies: &[f64], normalized_entropy: f64) -> (f64, Vec<f64>, f64) {
    let m = energies.len();
    if m <= 1 { return (0.0, vec![1.0; m], m as f64); }
    let m_f = m as f64;
    let target_ess = m_f.powf(1.0 - 0.5 * normalized_entropy.clamp(0.0, 1.0)).max(m_f.sqrt());
    let (mut e_min, mut e_max, mut n_fin) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
    for &e in energies { if e.is_finite() { e_min = e_min.min(e); e_max = e_max.max(e); n_fin += 1; } }
    let span = e_max - e_min;
    let u = u_mach_for_bits(53);
    if n_fin < 2 || !span.is_finite() || span <= u * e_max.abs().max(u) {
        return (0.0, vec![1.0 / m_f; m], m_f);
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0 / span);
    let hi_cap = (1.0 / u) / span;
    while gibbs_weights_ess(energies, hi).1 > target_ess && hi < hi_cap {
        hi *= 2.0;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if gibbs_weights_ess(energies, mid).1 > target_ess { lo = mid; } else { hi = mid; }
    }
    let (w, ess) = gibbs_weights_ess(energies, lo);
    (lo, w, ess)
}

fn invert_small_spd(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = mat.len();
    let u = u_mach_for_bits(53);
    let mut aug = vec![vec![0.0_f64; 2 * m]; m];
    for (i, row) in mat.iter().enumerate() {
        aug[i][..m].copy_from_slice(row);
        aug[i][m + i] = 1.0;
    }
    for col in 0..m {
        let piv = aug[col][col].max(u);
        for v in &mut aug[col] { *v /= piv; }
        let piv_row = aug[col].clone();
        for (row, rvec) in aug.iter_mut().enumerate() {
            if row != col {
                let f = rvec[col];
                for (dst, &src) in rvec.iter_mut().zip(piv_row.iter()) { *dst -= f * src; }
            }
        }
    }
    aug.into_iter().map(|r| r[m..].to_vec()).collect()
}

/// Scale-invariant tangential DPP repulsion F_i^{DPP} perp u_i for R_DPP = -0.5 log det(C + I/M).
pub fn tangential_dpp_forces(positions: &[Vec<f64>], weights: &[f64]) -> Vec<Vec<f64>> {
    let m = positions.len();
    if m == 0 { return Vec::new(); }
    let (d, u_mach) = (positions[0].len(), u_mach_for_bits(53));
    let mut mean = vec![0.0_f64; d];
    for (pos, &w) in positions.iter().zip(weights.iter()) {
        for (mi, &xi) in mean.iter_mut().zip(pos.iter()) { *mi += w * xi; }
    }
    let mean_norm = pairwise_l2_sq(&mean).sqrt();
    let units: Vec<Vec<f64>> = positions
        .iter()
        .map(|pos| {
            let orig_norm = pairwise_l2_sq(pos).sqrt().max(mean_norm);
            let mut diff: Vec<f64> = pos.iter().zip(mean.iter()).map(|(&x, &c)| x - c).collect();
            let nrm = pairwise_l2_sq(&diff).sqrt();
            if nrm > orig_norm * u_mach.sqrt() && nrm > u_mach {
                for v in &mut diff { *v /= nrm; }
            } else {
                diff.fill(0.0);
            }
            diff
        })
        .collect();
    let mut k_mat = vec![vec![0.0_f64; m]; m];
    for (i, ui) in units.iter().enumerate() {
        for (j, uj) in units.iter().enumerate() {
            k_mat[i][j] = pairwise_dot(ui, uj) + if i == j { 1.0 / (m as f64) } else { 0.0 };
        }
    }
    let k_inv = invert_small_spd(&k_mat);
    let mut forces = vec![vec![0.0_f64; d]; m];
    for (i, force_i) in forces.iter_mut().enumerate() {
        for (j, uj) in units.iter().enumerate() {
            let coeff = k_inv[i][j];
            for (fk, &uk) in force_i.iter_mut().zip(uj.iter()) { *fk += coeff * uk; }
        }
        let radial = pairwise_dot(force_i, &units[i]);
        for (fk, &uk) in force_i.iter_mut().zip(units[i].iter()) { *fk -= radial * uk; }
    }
    forces
}

/// Dimension-independent anisotropic diffusion amplitude sigma_t = sqrt(2 * lambda_t * (1 - H/2)).
#[inline]
pub fn anisotropic_diffusion_sigma(lambda_t: f64, normalized_entropy: f64) -> f64 {
    (2.0 * lambda_t.max(0.0) * (1.0 - 0.5 * normalized_entropy.clamp(0.0, 1.0))).sqrt()
}

/// Orthogonalized WFR respawn into S_t^perp for space-time ergodic sweeping with O(1) particles.
pub fn orthogonal_wfr_respawn(x_base: &[f64], basis: &[Vec<f64>], radius: f64, seed: u64) -> Vec<f64> {
    let d = x_base.len();
    let u = u_mach_for_bits(53);
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let mut v = vec![0.0_f64; d];
    for chunk in v.chunks_mut(2) {
        let (z0, z1) = box_muller(&mut rng);
        chunk[0] = z0;
        if chunk.len() == 2 { chunk[1] = z1; }
    }
    let orig_norm = pairwise_l2_sq(&v).sqrt().max(u);
    for q in basis {
        let proj = pairwise_dot(q, &v);
        for (vi, &qi) in v.iter_mut().zip(q.iter()) { *vi -= proj * qi; }
    }
    let nrm = pairwise_l2_sq(&v).sqrt();
    if nrm <= orig_norm * u.sqrt() { return x_base.to_vec(); }
    x_base.iter().zip(v.iter()).map(|(&xb, &vi)| xb + radius * vi / nrm).collect()
}
