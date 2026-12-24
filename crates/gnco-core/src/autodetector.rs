//! Gap 9: O(d) 13-dim dimensionless landscape spectrometer tau_t and parameter-free routing.

use crate::numerics::u_mach_for_bits;
use crate::secant_thermo::SecantMetrics;

/// 13 dimensionless landscape diagnostics in [0, 1]^13.
/// Index 3 (`tau_glass`) is strictly 0 on every convex quadratic regardless of kappa.
#[derive(Debug, Clone, Copy)]
pub struct LandscapeSpectrum {
    pub tau: [f64; 13],
}

/// 10 puzzle routing weights in [0, 1]^10:
/// [0:Muon, 1:Adam, 2:LanczosHVP, 3:Homotopy, 4:GAD_WTM, 5:WFR_CBO, 6:BlockSplit, 7:SchedFree, 8:KahanSR, 9:ChaosFilter]
#[derive(Debug, Clone, Copy)]
pub struct PuzzleRouting {
    pub weights: [f64; 10],
}

/// Computes the 13-dim spectrum from exact quadratic-null anharmonicity and secant invariants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_landscape(
    f_prev: f64,
    f_curr: f64,
    s: &[f64],
    g_prev: &[f64],
    g_curr: &[f64],
    secant: SecantMetrics,
    frenet_tau: f64,
    block_frust: f64,
    mantissa_bits: u32,
) -> LandscapeSpectrum {
    let u = u_mach_for_bits(mantissa_bits);
    let _ = (s, g_prev);
    let trap_quad = secant.gs_prev + 0.5 * secant.sy;
    let df = f_curr - f_prev;
    let s_norm = secant.s_norm_sq.sqrt();
    let g_scale = 0.5 * (secant.g_prev_sq.sqrt() + secant.g_curr_sq.sqrt()) * s_norm;
    // Algebraic pairwise-sum error bound: 4 terms * gamma_eff(~2u) = 8*u (zero magic constants).
    let fp_bound = 8.0 * u * (f_prev.abs() + f_curr.abs() + trap_quad.abs() + g_scale);
    let anharm_err = ((df - trap_quad).abs() - fp_bound).max(0.0);
    let denom = g_scale + trap_quad.abs() + fp_bound + u;

    // tau_3 = tau_glass: strictly 0 on any convex quadratic (even kappa = 10^12); finite-guarded for extreme f.
    let tau_glass = if anharm_err.is_finite() && denom.is_finite() && denom > 0.0 {
        (anharm_err / denom).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let tau_nonconvex = (-secant.rayleigh_cos).clamp(0.0, 1.0);
    let tau_saddle = if secant.rayleigh_cos < 0.0 && secant.grad_ratio <= 1.0 { tau_nonconvex } else { 0.0 };
    let tau_ill_cond = (1.0 - secant.rayleigh_cos * secant.rayleigh_cos).clamp(0.0, 1.0).sqrt();
    let tau_nonsmooth = if tau_glass > 0.0 { (0.5 * (1.0 - secant.grad_align_cos)).clamp(0.0, 1.0) } else { 0.0 };
    let tau_noise = (0.5 * (1.0 - frenet_tau)).clamp(0.0, 1.0);
    let tau_frust = block_frust.clamp(0.0, 1.0);
    let tau_narrow = (tau_ill_cond * (1.0 - tau_noise)).clamp(0.0, 1.0);
    let tau_plateau = (1.0 - (secant.grad_ratio / (1.0 + secant.grad_ratio))).clamp(0.0, 1.0);
    let tau_chaos = if secant.chaos_chi < -1.0 && frenet_tau <= 0.0 {
        let exc = -1.0 - secant.chaos_chi;
        (exc / (1.0 + exc)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let f_mag = f_curr.abs().max(f_prev.abs()).max(u);
    let step_snr_floor = 2.0 * u * f_mag;
    let tau_fp_swamp = if df.abs() <= step_snr_floor && g_scale > u * f_mag { 1.0 } else { 0.0 };
    let tau_multi_basin = (tau_glass * (1.0 - secant.progress_rho.clamp(0.0, 1.0))).clamp(0.0, 1.0);
    let g_max = g_curr.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let (g_l1_sc, g_l2_sc) = if g_max.is_finite() && g_max > 0.0 {
        let (inv, mut s1, mut c1, mut s2, mut c2) = (1.0 / g_max, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for &v in g_curr {
            let a = v.abs() * inv;
            let t1 = s1 + a;
            if t1.is_finite() { c1 += if s1.abs() >= a { (s1 - t1) + a } else { (a - t1) + s1 }; }
            s1 = t1;
            let sq = a * a;
            let t2 = s2 + sq;
            if t2.is_finite() { c2 += if s2.abs() >= sq { (s2 - t2) + sq } else { (sq - t2) + s2 }; }
            s2 = t2;
        }
        ((s1 + c1).max(0.0), (s2 + c2).max(0.0).sqrt().max(u))
    } else { (0.0, 1.0) };
    let d_sqrt = (g_curr.len().max(1) as f64).sqrt();
    let tau_separable = (1.0 - (g_l1_sc / (d_sqrt * g_l2_sc)).clamp(0.0, 1.0)).clamp(0.0, 1.0);

    LandscapeSpectrum {
        tau: [
            tau_nonconvex, tau_saddle, tau_ill_cond, tau_glass, tau_nonsmooth, tau_noise,
            tau_frust, tau_narrow, tau_plateau, tau_chaos, tau_fp_swamp, tau_multi_basin,
            tau_separable,
        ],
    }
}

/// Parameter-free binary routing matrix B in {0,1}^{10 x 13} mapping tau_t to 10 puzzle weights.
const ROUTING_MASK: [[u8; 13]; 10] = [
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], // Muon
    [0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1], // Adam
    [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], // Lanczos-HVP
    [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0], // Homotopy
    [1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0], // GAD+WTM
    [0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0], // WFR/CBO+Levy
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1], // Block Split
    [0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0], // Schedule-Free
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], // Kahan+SR
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], // Chaos Filter
];

/// Parameter-free binary log-routing with algebraic 1/2 anti-chatter smoothing (Gap 7/9 constant).
pub fn route_puzzles(spec: LandscapeSpectrum, prev: Option<PuzzleRouting>) -> PuzzleRouting {
    let mut out = [0.0_f64; 10];
    for (p, row) in ROUTING_MASK.iter().enumerate() {
        let mut prod_complement = 1.0_f64;
        for (j, &bit) in row.iter().enumerate() {
            if bit == 1 {
                prod_complement *= 1.0 - spec.tau[j].clamp(0.0, 1.0);
            }
        }
        let raw = (1.0 - prod_complement).clamp(0.0, 1.0);
        out[p] = match prev {
            Some(prev_r) => 0.5 * prev_r.weights[p] + 0.5 * raw,
            None => raw,
        };
    }
    PuzzleRouting { weights: out }
}
