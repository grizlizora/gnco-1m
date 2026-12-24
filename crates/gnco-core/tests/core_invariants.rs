//! Integration tests for gnco-core numerics & credit invariants.

use gnco_core::autodetector::diagnose_landscape;
use gnco_core::budget_credit::{ComputeTier, CreditAccumulator};
use gnco_core::energy_math::relativistic_scale_factor;
use gnco_core::numerics::{pairwise_dot, pairwise_l2_sq, pairwise_sum, stochastic_round_f32, u_mach_for_bits};
use gnco_core::secant_thermo::compute_secant_metrics_diff;
use gnco_core::signed_secant::SignedSecantMetric;
use gnco_core::spectral_block::SpectralBlockMetric;
use gnco_core::spectral_remez::{matrix_structure_tau, polar_express_remez3};

#[test]
fn pairwise_sum_beats_naive_at_million_dim() {
    let d = 1_000_000usize;
    let val = 1.0_f64 / 3.0_f64;
    let xs = vec![val; d];
    let ps = pairwise_sum(&xs);
    let expected = (d as f64) * val;
    let rel_err = (ps - expected).abs() / expected.abs();
    assert!(rel_err <= 8.0 * u_mach_for_bits(53), "rel_err={rel_err:e}");
}

#[test]
fn stochastic_rounding_is_unbiased() {
    let target = 1.0_f64 + 2.0_f64.powi(-26);
    let mut rng = 42u64;
    let n = 40_000usize;
    let mut acc = 0.0_f64;
    for _ in 0..n {
        acc += stochastic_round_f32(target, &mut rng) as f64;
    }
    assert!((acc / (n as f64) - target).abs() < 1e-8);
}

#[test]
fn adversarial_stall_respects_ceiling() {
    let eps = 0.05;
    let mut acc = CreditAccumulator::new(eps, 8.0);
    for _ in 0..2000 {
        acc.tick_base_step();
        let _ = acc.try_spend(2.0, ComputeTier::Tier2SubspaceEscape);
        assert!(acc.amortized_ratio() <= 1.0 + eps + 1e-12);
    }
}

#[test]
fn signed_secant_polar_reflection_is_spd_and_preserves_covariant_energy() {
    let mut m = SignedSecantMetric::new(6);
    let s_neg = vec![1.0, 0.2, -0.3, 0.4];
    let y_neg = vec![-2.5, 0.8, 0.6, -1.1]; // negative curvature <s, y> < 0
    assert!(pairwise_dot(&s_neg, &y_neg) < 0.0);
    assert!(m.push(&s_neg, &y_neg, 53));
    let mut p = vec![0.7, -1.2, 0.5, 0.9];
    let q_old = pairwise_dot(&p, &m.apply(&p));
    assert!(q_old > 0.0);
    let s_pos = vec![-0.4, 1.1, 0.2, -0.5];
    let y_pos = vec![-1.2, 3.3, 0.6, -1.5];
    assert!(m.push(&s_pos, &y_pos, 53));
    m.transport_momentum(&mut p, q_old, 53);
    let q_new = pairwise_dot(&p, &m.apply(&p));
    assert!((q_new - q_old).abs() <= 1e-11 * q_old.max(1.0));
    assert_eq!(m.memory_scalars(), 2 * 2 * 4 + 2);
    m.clear();
    assert_eq!(m.memory_scalars(), 0);
}

#[test]
fn relativistic_transport_and_remez3_invariants_hold() {
    let c = 1.0_f64;
    let (q, v) = (18.0_f64, 40.0_f64);
    let k_target = 5.0_f64;
    let beta = relativistic_scale_factor(k_target, q, v, c);
    let (q_s, v_s) = (beta * beta * q, beta * beta * v);
    let k_new = q_s / ((1.0 + v_s / (c * c)).sqrt() + 1.0);
    assert!((k_new - k_target).abs() / k_target < 1e-13);

    assert_eq!(matrix_structure_tau(&[1.0, 2.0, 3.0, 4.0], 1, 4, 53), 0.0);
    assert_eq!(matrix_structure_tau(&[3.0, 0.0, 0.0, 7.0], 2, 2, 53), 0.0);
    let mat = [4.0, 1.5, 0.5, 0.2, 1.0, 0.3];
    let (q_mat, m_op, iters) = polar_express_remez3(&mat, 2, 3, 0.0, 53);
    assert!(iters >= 1 && m_op.len() == 4 && (m_op[1] - m_op[2]).abs() < 1e-12);
    assert!(m_op[0] > 0.0 && m_op[0] * m_op[3] - m_op[1] * m_op[2] > 0.0);
    for r in 0..2 {
        for col in 0..3 {
            let mp = m_op[r * 2] * mat[col] + m_op[r * 2 + 1] * mat[3 + col];
            assert!((q_mat[r * 3 + col] - mp).abs() < 1e-12);
        }
    }
    assert!(SpectralBlockMetric::try_new(10, vec![(3, 3)]).is_err());
    for bad in [[1e200_f64; 4], [f64::NAN, 1.0, 1.0, 1.0]] {
        assert!(matrix_structure_tau(&bad, 2, 2, 53).is_finite());
        let (qb, mb, _) = polar_express_remez3(&bad, 2, 2, 0.0, 53);
        assert!(qb.iter().all(|v| v.is_finite()) && mb.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn pairwise_nan_is_never_swallowed() {
    assert!(pairwise_dot(&[f64::NAN, 0.0], &[1.0, 1.0]).is_nan());
    assert!(pairwise_dot(&[1.0, 0.0], &[f64::NAN, 0.0]).is_nan());
    assert!(pairwise_l2_sq(&[f64::NAN, 0.0]).is_nan());
}

#[test]
fn pairwise_subnormal_and_extreme_autodetector_stay_finite() {
    let dot = pairwise_dot(&[1e-315_f64, 0.0], &[1e200_f64, 0.0]);
    assert!(dot.is_finite() && dot > 0.0, "dot={dot:e}");
    assert!(pairwise_l2_sq(&[1e-315_f64, 0.0]).is_finite());
    assert_eq!(pairwise_dot(&[1e200_f64, -1e200_f64], &[1e200_f64, 1e200_f64]), 0.0);
    let (s, gp, gc) = ([1.0, 0.0], [1.0, 0.0], [2.0, 0.0]);
    let sec = compute_secant_metrics_diff(&s, &gp, &gc, f64::MAX, 1.0, 53);
    let spec = diagnose_landscape(0.0, f64::MAX, &s, &gp, &gc, sec, 1.0, 0.0, 53);
    assert!(spec.tau[3].is_finite() && (0.0..=1.0).contains(&spec.tau[3]));
}

#[test]
fn spectral_block_memory_scalars_counts_lazy_cache() {
    let mut sb = SpectralBlockMetric::try_new(16, vec![(4, 4)]).unwrap();
    // Includes pre-allocated work_d (16) + 6 per-block scalar arrays (6 * 1 = 6) = 22.
    assert_eq!(sb.memory_scalars(), 22);
    let p: Vec<f64> = (0..16).map(|i| ((i * 7 + 3) % 13) as f64 - 5.5).collect();
    let s = vec![0.1_f64; 16];
    let gp = vec![0.2_f64; 16];
    let gc = vec![0.5_f64; 16];
    sb.update_diff(&p, &s, &gp, &gc, 1.0, 0.8, 0.8, 0.0, 0.0, 53);
    // Must include work_d (16) + 6*B (6) + m_ops (16) + p_hat_prev (16) + m_hat (16) = 70 scalars.
    assert!(sb.memory_scalars() >= 70, "mem={}", sb.memory_scalars());
}

#[test]
fn inf_nan_blue_scaling_and_core_engine_guards() {
    use gnco_core::energy_math::relativistic_kinetic;
    use gnco_core::engine::{CoreAblation, CoreEngine};
    use gnco_core::numerics::pairwise_l2_norm;
    assert!(pairwise_l2_norm(&[1e-200_f64]) > 0.5e-200 && relativistic_kinetic(4.0, 1e200).1.is_finite());
    assert_eq!(pairwise_l2_sq(&[f64::INFINITY]), f64::INFINITY);
    assert_eq!(pairwise_dot(&[f64::INFINITY, 1.0], &[1.0, 1.0]), f64::INFINITY);
    assert!(u_mach_for_bits(0).is_finite() && u_mach_for_bits(u32::MAX).is_finite());
    let mut e0 = CoreEngine::new(vec![], 0.05, 53, CoreAblation::default());
    assert!(!e0.tell_and_step_into(1.0, &[], 2, &mut []).ledger_accepted);
    for sc in [1e200_f64, 1e-200_f64] {
        let mut eng = CoreEngine::new(vec![sc, -sc, sc, -sc], 0.05, 53, CoreAblation::default());
        let mut out = vec![0.0; 4];
        let _ = eng.tell_and_step_into(sc, &[sc, -sc, sc, -sc], 2, &mut out);
        let _ = eng.tell_and_step_into(0.5 * sc, &[0.5 * sc, -0.5 * sc, 0.5 * sc, -0.5 * sc], 2, &mut out);
        assert!(out.iter().all(|v| v.is_finite()) && eng.x.iter().all(|v| v.is_finite()));
        assert!(!eng.tell_and_step_into(f64::NAN, &[1.0; 4], 2, &mut out).ledger_accepted);
        assert!(!eng.tell_and_step_into(f64::NEG_INFINITY, &[1.0; 4], 2, &mut out).ledger_accepted && eng.x.iter().all(|v| v.is_finite()));
    }
}
