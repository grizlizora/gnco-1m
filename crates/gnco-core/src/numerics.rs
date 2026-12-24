//! Numerical survival layer: 4-lane SIMD single-pass pairwise+Neumaier reductions, SR & SplitMix64.

const LEAF_BLOCK: usize = 64;
const SCALE_HI: f64 = 1.0e150;
const SCALE_LO: f64 = 1.0e-150;
#[inline] pub fn u_mach_for_bits(mantissa_bits: u32) -> f64 { 2.0_f64.powi(-(mantissa_bits.clamp(1, 1022) as i32)) }
#[inline] pub fn scale_covariant_eps(scale: f64, u_mach: f64) -> f64 { scale.abs().max(u_mach) * u_mach }
#[inline] fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if t.is_finite() { *comp += if sum.abs() >= x.abs() { (*sum - t) + x } else { (x - t) + *sum }; }
    *sum = t;
}
pub fn kahan_neumaier_sum(xs: &[f64]) -> f64 {
    let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
    for &x in xs { neumaier_add(&mut sum, &mut comp, x); }
    sum + comp
}
pub fn pairwise_sum(xs: &[f64]) -> f64 {
    if xs.len() <= LEAF_BLOCK { return kahan_neumaier_sum(xs); }
    let mid = xs.len() / 2;
    pairwise_sum(&xs[..mid]) + pairwise_sum(&xs[mid..])
}

fn pairwise_dot_scaled(a: &[f64], b: &[f64], inv_a: f64, inv_b: f64) -> f64 {
    if a.len() <= LEAF_BLOCK {
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) { neumaier_add(&mut sum, &mut comp, (x * inv_a) * (y * inv_b)); }
        return sum + comp;
    }
    let mid = a.len() / 2;
    pairwise_dot_scaled(&a[..mid], &b[..mid], inv_a, inv_b) + pairwise_dot_scaled(&a[mid..], &b[mid..], inv_a, inv_b)
}

/// 4-lane SIMD single-pass dot product with 64-elem leaves, Neumaier merge & simultaneous Blue check.
pub fn pairwise_dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "pairwise_dot length mismatch");
    if a.is_empty() { return 0.0; }
    let (mut sum, mut comp, mut max_a, mut max_b) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (ca, cb) in a.chunks(LEAF_BLOCK).zip(b.chunks(LEAF_BLOCK)) {
        let (mut s0, mut s1, mut s2, mut s3, mut ma, mut mb) = (0.0, 0.0, 0.0, 0.0, 0.0_f64, 0.0_f64);
        let (n4, mut i) = (ca.len() & !3, 0);
        while i < n4 {
            let (a0, a1, a2, a3) = (ca[i], ca[i + 1], ca[i + 2], ca[i + 3]);
            let (b0, b1, b2, b3) = (cb[i], cb[i + 1], cb[i + 2], cb[i + 3]);
            s0 += a0 * b0; s1 += a1 * b1; s2 += a2 * b2; s3 += a3 * b3;
            ma = ma.max(a0.abs()).max(a1.abs()).max(a2.abs()).max(a3.abs());
            mb = mb.max(b0.abs()).max(b1.abs()).max(b2.abs()).max(b3.abs());
            i += 4;
        }
        while i < ca.len() { let (ai, bi) = (ca[i], cb[i]); s0 += ai * bi; ma = ma.max(ai.abs()); mb = mb.max(bi.abs()); i += 1; }
        max_a = max_a.max(ma); max_b = max_b.max(mb);
        neumaier_add(&mut sum, &mut comp, (s0 + s1) + (s2 + s3));
    }
    let fast = sum + comp;
    if fast.is_nan() && (a.iter().any(|v| v.is_nan()) || b.iter().any(|v| v.is_nan())) { return f64::NAN; }
    if max_a == 0.0 || max_b == 0.0 { return if fast.is_nan() { f64::NAN } else { 0.0 }; }
    if !fast.is_finite() || max_a > SCALE_HI || max_b > SCALE_HI || max_a < SCALE_LO || max_b < SCALE_LO {
        if !max_a.is_finite() || !max_b.is_finite() { return fast; }
        let sa = if max_a > SCALE_HI || max_a < SCALE_LO { max_a.max(f64::MIN_POSITIVE) } else { 1.0 };
        let sb = if max_b > SCALE_HI || max_b < SCALE_LO { max_b.max(f64::MIN_POSITIVE) } else { 1.0 };
        let sc = pairwise_dot_scaled(a, b, 1.0 / sa, 1.0 / sb);
        let prod = sa * sb;
        return if sc == 0.0 { 0.0 } else if prod.is_finite() && prod > 0.0 { sc * prod } else { (sc * sa) * sb };
    }
    fast
}
/// 4-lane SIMD single-pass squared L2 norm with Neumaier leaf merge & simultaneous Blue check.
pub fn pairwise_l2_sq(xs: &[f64]) -> f64 {
    if xs.is_empty() { return 0.0; }
    let (mut sum, mut comp, mut max_x) = (0.0_f64, 0.0_f64, 0.0_f64);
    for c in xs.chunks(LEAF_BLOCK) {
        let (mut s0, mut s1, mut s2, mut s3, mut mx, n4, mut i) = (0.0, 0.0, 0.0, 0.0, 0.0_f64, c.len() & !3, 0);
        while i < n4 {
            let (x0, x1, x2, x3) = (c[i], c[i + 1], c[i + 2], c[i + 3]);
            s0 += x0 * x0; s1 += x1 * x1; s2 += x2 * x2; s3 += x3 * x3;
            mx = mx.max(x0.abs()).max(x1.abs()).max(x2.abs()).max(x3.abs());
            i += 4;
        }
        while i < c.len() { let xi = c[i]; s0 += xi * xi; mx = mx.max(xi.abs()); i += 1; }
        max_x = max_x.max(mx);
        neumaier_add(&mut sum, &mut comp, (s0 + s1) + (s2 + s3));
    }
    let fast = sum + comp;
    if fast.is_nan() || xs.iter().any(|v| v.is_nan()) { return f64::NAN; }
    if !max_x.is_finite() { return f64::INFINITY; } else if max_x == 0.0 { return 0.0; }
    if !fast.is_finite() || max_x > SCALE_HI || max_x < SCALE_LO {
        let sx = max_x.max(f64::MIN_POSITIVE);
        let sc = pairwise_dot_scaled(xs, xs, 1.0 / sx, 1.0 / sx);
        return if sc == 0.0 { 0.0 } else { (sc * sx) * sx };
    }
    fast
}
/// Overflow/underflow-safe Blue-scaled L2 norm across [1e-300, 1e300].
pub fn pairwise_l2_norm(xs: &[f64]) -> f64 {
    let sq = pairwise_l2_sq(xs);
    if sq.is_finite() && (sq > SCALE_LO || (sq == 0.0 && xs.iter().all(|&v| v == 0.0))) { return sq.sqrt(); }
    if sq.is_nan() || xs.iter().any(|v| v.is_nan()) { return f64::NAN; }
    let max_x = xs.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    if !max_x.is_finite() { return f64::INFINITY; } else if max_x == 0.0 { return 0.0; }
    let sx = max_x.max(f64::MIN_POSITIVE);
    pairwise_dot_scaled(xs, xs, 1.0 / sx, 1.0 / sx).max(0.0).sqrt() * sx
}
#[inline] pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
#[inline] pub fn unit_uniform(state: &mut u64) -> f64 { ((splitmix64(state) >> 11) as f64) * 2.0_f64.powi(-53) }
pub fn box_muller(state: &mut u64) -> (f64, f64) {
    let r = (-2.0 * unit_uniform(state).max(f64::MIN_POSITIVE).ln()).sqrt();
    let theta = core::f64::consts::TAU * unit_uniform(state);
    (r * theta.cos(), r * theta.sin())
}
pub fn stochastic_round_f32(val: f64, rng: &mut u64) -> f32 {
    if !val.is_finite() || val == 0.0 { return val as f32; }
    let approx = val as f32;
    let approx_f64 = approx as f64;
    if approx_f64 == val { return approx; }
    let (lo, hi) = if approx_f64 < val { (approx, approx.next_up()) } else { (approx.next_down(), approx) };
    let span = (hi as f64) - (lo as f64);
    if !span.is_finite() || span <= 0.0 { return approx; }
    if unit_uniform(rng) < ((val - (lo as f64)) / span).clamp(0.0, 1.0) { hi } else { lo }
}
pub fn stochastic_round_bf16(val: f64, rng: &mut u64) -> f32 {
    if !val.is_finite() || val == 0.0 { return val as f32; }
    let (sign, mag) = (if val < 0.0 { -1.0_f64 } else { 1.0_f64 }, val.abs());
    let mut lo_bits = (mag as f32).to_bits() & 0xFFFF_0000;
    let mut lo = f32::from_bits(lo_bits) as f64;
    if lo > mag && lo_bits >= 0x0001_0000 { lo_bits -= 0x0001_0000; lo = f32::from_bits(lo_bits) as f64; }
    let hi = f32::from_bits(lo_bits.saturating_add(0x0001_0000)) as f64;
    let chosen = if hi > lo && hi.is_finite() && unit_uniform(rng) < ((mag - lo) / (hi - lo)).clamp(0.0, 1.0) { hi } else { lo };
    (sign * chosen) as f32
}
