//! Stack-only O(md) cached Gram rank probe & O(m^2) shift/append helper for SignedSecantMetric.

use crate::gram_exact::check_gram_full_rank;
use crate::numerics::pairwise_dot;

/// O(md) candidate probe: computes m dots once, checks cached (m+1)x(m+1) rank & picks eviction slot.
/// Scans `0..m` when rank-deficient (preventing duplicate newest vector) and `0..(m-1)` when full-rank
/// so normal L-BFGS ring eviction preserves the freshest curvature pair `m - 1`.
#[allow(clippy::needless_range_loop)]
pub fn gram_cache_probe(
    g_ss: &[[f64; 8]; 8], s_norms: &[f64; 8], vecs: &[Vec<f64>], cand: &[f64],
    cand_sq: f64, cand_norm: f64, min_pivot: f64,
) -> ([f64; 8], bool, usize) {
    let m = vecs.len().min(8);
    let (mut dots, mut best_all, mut best_c_all, mut best_old, mut best_c_old) = ([0.0_f64; 8], 0, -1.0_f64, 0, -1.0_f64);
    for k in 0..m {
        dots[k] = pairwise_dot(&vecs[k], cand);
        let denom = s_norms[k] * cand_norm;
        let col = if denom > f64::MIN_POSITIVE { dots[k].abs() / (denom + min_pivot) } else { 0.0 };
        if col > best_c_all { best_c_all = col; best_all = k; }
        if k + 1 < m && col > best_c_old { best_c_old = col; best_old = k; }
    }
    let full_rank = if (2..8).contains(&m) {
        let mut g = *g_ss;
        for k in 0..m { g[k][m] = dots[k]; g[m][k] = dots[k]; }
        g[m][m] = cand_sq;
        check_gram_full_rank(&g, m + 1, min_pivot)
    } else {
        true
    };
    let mut evict = best_old;
    if !full_rank && best_all + 1 == m && m >= 2 {
        let (mut g_old, mut n_old) = (*g_ss, *s_norms);
        gram_cache_update(&mut g_old, &mut n_old, m, Some(best_old), &dots, cand_sq, cand_norm);
        if !check_gram_full_rank(&g_old, m, min_pivot) {
            let (mut g_new, mut n_new) = (*g_ss, *s_norms);
            gram_cache_update(&mut g_new, &mut n_new, m, Some(best_all), &dots, cand_sq, cand_norm);
            if check_gram_full_rank(&g_new, m, min_pivot) { evict = best_all; }
        }
    }
    (dots, full_rank, evict)
}

/// O(m^2) stack Gram cache shift/append after optional eviction.
#[allow(clippy::needless_range_loop)]
pub fn gram_cache_update(
    g_ss: &mut [[f64; 8]; 8], s_norms: &mut [f64; 8], len: usize, evict: Option<usize>,
    dots: &[f64; 8], cand_sq: f64, cand_norm: f64,
) {
    let mut d_row = *dots;
    let new_idx = match evict {
        Some(ev) if ev < len => {
            for i in ev..(len - 1) {
                s_norms[i] = s_norms[i + 1]; d_row[i] = d_row[i + 1];
                for j in 0..len { g_ss[i][j] = g_ss[i + 1][j]; }
            }
            for i in 0..(len - 1) { for j in ev..(len - 1) { g_ss[i][j] = g_ss[i][j + 1]; } }
            len - 1
        }
        _ => len.min(7),
    };
    for k in 0..new_idx { g_ss[k][new_idx] = d_row[k]; g_ss[new_idx][k] = d_row[k]; }
    g_ss[new_idx][new_idx] = cand_sq; s_norms[new_idx] = cand_norm;
}
