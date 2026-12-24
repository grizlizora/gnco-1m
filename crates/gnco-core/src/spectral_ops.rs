//! Low-level 2D block orientation, Gram, matmul, and slice-vectorized blend kernels.

pub fn matmul_into(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, c: &mut [f64]) {
    c.fill(0.0);
    for i in 0..m {
        let ci = &mut c[i * n..(i + 1) * n];
        let ai = &a[i * k..(i + 1) * k];
        for (t, &ait) in ai.iter().enumerate() {
            let bt = &b[t * n..(t + 1) * n];
            for (cij, &btj) in ci.iter_mut().zip(bt.iter()) { *cij += ait * btj; }
        }
    }
}

pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    matmul_into(a, b, m, k, n, &mut c);
    c
}

pub fn orient_block(slice: &[f64], rows: usize, cols: usize) -> (Vec<f64>, usize, usize, bool) {
    if rows <= cols { return (slice.to_vec(), rows, cols, false); }
    let mut out = vec![0.0_f64; rows * cols];
    for i in 0..rows { for j in 0..cols { out[j * rows + i] = slice[i * cols + j]; } }
    (out, cols, rows, true)
}

pub fn unorient_block(mat: &[f64], p: usize, q: usize, transposed: bool) -> Vec<f64> {
    if !transposed { return mat.to_vec(); }
    let mut out = vec![0.0_f64; p * q];
    for i in 0..p { for j in 0..q { out[j * p + i] = mat[i * q + j]; } }
    out
}

pub fn gram_pp_t(mat: &[f64], p: usize, q: usize) -> Vec<f64> {
    let mut a0 = vec![0.0_f64; p * p];
    for i in 0..p {
        let ri = &mat[i * q..(i + 1) * q];
        for j in i..p {
            let rj = &mat[j * q..(j + 1) * q];
            let mut s = 0.0_f64;
            for k in 0..q { s += ri[k] * rj[k]; }
            a0[i * p + j] = s; a0[j * p + i] = s;
        }
    }
    a0
}

/// Zero-alloc slice-vectorized 2D block blend: out_b = om_l * out_b + a_l * (M_op * wb).
pub fn blend_2d_block(m_op: &[f64], wb: &[f64], out_b: &mut [f64], r: usize, c: usize, om_l: f64, a_l: f64) {
    for oi in out_b.iter_mut() { *oi *= om_l; }
    if r <= c {
        for i in 0..r {
            let oi = &mut out_b[i * c..(i + 1) * c];
            let mi = &m_op[i * r..(i + 1) * r];
            for (t, &mit) in mi.iter().enumerate() {
                let sc = a_l * mit;
                for (oij, &wtj) in oi.iter_mut().zip(&wb[t * c..(t + 1) * c]) { *oij += sc * wtj; }
            }
        }
    } else {
        for i in 0..r {
            let oi = &mut out_b[i * c..(i + 1) * c];
            let wi = &wb[i * c..(i + 1) * c];
            for (j, oij) in oi.iter_mut().enumerate() {
                let mj = &m_op[j * c..(j + 1) * c];
                let mut s = 0.0_f64;
                for (&mjt, &wit) in mj.iter().zip(wi.iter()) { s += mjt * wit; }
                *oij += a_l * s;
            }
        }
    }
}
