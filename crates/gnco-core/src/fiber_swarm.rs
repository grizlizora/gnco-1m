//! Gap 8: 3d-6d Holographic Fiber-Bundle swarm and affine-hull merge (never naive barrier mean).

use crate::numerics::{box_muller, pairwise_dot, pairwise_l2_sq, u_mach_for_bits};

/// Holographic swarm storing M virtual particles in (1 + k)*d <= 5d parameter-size scalars.
#[derive(Debug, Clone)]
pub struct FiberSwarm {
    pub base: Vec<f64>,
    pub basis_q: Vec<Vec<f64>>,
    pub coords_z: Vec<Vec<f64>>,
    pub weights: Vec<f64>,
    pub sigma_perp: f64,
    pub step_index: u64,
    pub seed: u64,
}

impl FiberSwarm {
    pub fn new(base: Vec<f64>, rank: usize, num_particles: usize, sigma_perp: f64, seed: u64) -> Self {
        let (m, k) = (num_particles.max(1), rank.clamp(1, 4));
        let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut coords_z = vec![vec![0.0_f64; k]; m];
        for z in coords_z.iter_mut().skip(1) {
            for zj in z.iter_mut() { *zj = box_muller(&mut rng).0; }
        }
        Self {
            base, basis_q: Vec::new(), coords_z, weights: vec![1.0 / (m as f64); m],
            sigma_perp: sigma_perp.max(0.0), step_index: 0, seed,
        }
    }

    /// Updates orthonormal fiber basis Q_t (Gram-Schmidt residual compared against original norm).
    pub fn update_basis(&mut self, dir: &[f64], max_rank: usize) {
        let cap = max_rank.clamp(1, 4);
        let u = u_mach_for_bits(53);
        let orig_norm = pairwise_l2_sq(dir).sqrt();
        if orig_norm <= u {
            return;
        }
        let mut v = dir.to_vec();
        for q in &self.basis_q {
            let proj = pairwise_dot(q, &v);
            for (vi, &qi) in v.iter_mut().zip(q.iter()) { *vi -= proj * qi; }
        }
        let nrm = pairwise_l2_sq(&v).sqrt();
        if nrm <= orig_norm * u.sqrt() {
            return;
        }
        for vi in &mut v { *vi /= nrm; }
        if self.basis_q.len() >= cap {
            self.basis_q.remove(0);
        }
        self.basis_q.push(v);
    }

    /// Materializes virtual particle i: x^{(i)} = x_bar + Q_t z^{(i)} + sigma_perp * Phi_PRNG(i, t).
    pub fn materialize_particle(&self, idx: usize) -> Vec<f64> {
        let mut x = self.base.clone();
        if let Some(z) = self.coords_z.get(idx) {
            for (q, &zj) in self.basis_q.iter().zip(z.iter()) {
                for (xi, &qi) in x.iter_mut().zip(q.iter()) { *xi += qi * zj; }
            }
        }
        if self.sigma_perp > 0.0 && idx > 0 {
            let mut rng = self
                .seed
                .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add(self.step_index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let scale = self.sigma_perp / (x.len().max(1) as f64).sqrt();
            for chunk in x.chunks_mut(2) {
                let (n0, n1) = box_muller(&mut rng);
                chunk[0] += scale * n0;
                if chunk.len() == 2 { chunk[1] += scale * n1; }
            }
        }
        x
    }

    /// Exact live scalar count stored across base, basis_q, coords_z, and weights.
    pub fn memory_scalars(&self) -> usize {
        let q_len: usize = self.basis_q.iter().map(Vec::len).sum();
        let z_len: usize = self.coords_z.iter().map(Vec::len).sum();
        self.base.len() + q_len + z_len + self.weights.len()
    }
}

/// Affine-hull merge anchored at the lowest-loss candidate: never falls onto a barrier midpoint.
pub fn affine_hull_merge(candidates: &[Vec<f64>], values: &[f64]) -> Vec<f64> {
    if candidates.is_empty() || values.len() != candidates.len() { return Vec::new(); }
    let best_idx = match values.iter().enumerate().filter(|(_, v)| v.is_finite()).min_by(|a, b| a.1.total_cmp(b.1)) {
        Some((i, _)) => i,
        None => return candidates[0].clone(),
    };
    let (best, f_best) = (&candidates[best_idx], values[best_idx]);
    let mut merged = best.clone();
    let f_scale = values
        .iter().filter(|v| v.is_finite()).map(|&v| (v - f_best).abs()).fold(0.0_f64, f64::max).max(u_mach_for_bits(53));
    let mut weight_sum = 1.0_f64;
    for (i, cand) in candidates.iter().enumerate() {
        if i == best_idx || !values[i].is_finite() || cand.len() != best.len() { continue; }
        let gap = (values[i] - f_best).max(0.0) / f_scale;
        let theta = (-2.0 * gap * gap).exp() / (candidates.len() as f64);
        weight_sum += theta;
        for (mi, (&ci, &bi)) in merged.iter_mut().zip(cand.iter().zip(best.iter())) {
            *mi += theta * (ci - bi);
        }
    }
    if weight_sum > 1.0 {
        let inv = 1.0 / weight_sum;
        for (mi, &bi) in merged.iter_mut().zip(best.iter()) { *mi = bi + inv * (*mi - bi); }
    }
    merged
}
