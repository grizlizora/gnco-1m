//! Gap 7: Scale-free 5-phase switcher with Landau cusp Schmitt gates and zero magic numbers.

/// Exact Landau cusp critical field constant 2 / (3 * sqrt(3)).
pub const LANDAU_CUSP_FACTOR: f64 = 0.384_900_179_459_750_5;

/// Dimensionless G_f x G_x invariant observables driving the 5-phase stick-breaking simplex.
#[derive(Debug, Clone, Copy)]
pub struct PhaseObservables {
    pub chaos_chi: f64,
    pub frenet_coherence: f64,
    pub rayleigh_cos: f64,
    pub progress_rho: f64,
    pub grad_ratio: f64,
    pub ess_fraction: f64,
    pub swarm_size: usize,
    pub window_k: usize,
}

/// Online Welford scale tracker for a dimensionless observable (zero magic deadband width).
#[derive(Debug, Clone, Copy)]
pub struct SchmittGate {
    pub q: f64,
    pub mean: f64,
    pub m2: f64,
    pub count: u64,
}

impl Default for SchmittGate {
    fn default() -> Self {
        Self { q: -1.0, mean: 0.0, m2: 0.0, count: 0 }
    }
}

impl SchmittGate {
    /// Updates q via exact stationary branch of V(q;h) = q^4/4 - q^2/2 - (2/(3*sqrt(3))) h q.
    pub fn update(&mut self, y: f64, y_star: f64) -> f64 {
        self.count += 1;
        let delta = y - self.mean;
        self.mean += delta / (self.count as f64);
        self.m2 += delta * (y - self.mean);
        let sigma = if self.count > 1 { (self.m2 / ((self.count - 1) as f64)).sqrt() } else { 0.0 };
        let h = if sigma > f64::EPSILON {
            (y - y_star) / sigma
        } else if y > y_star { 2.0 } else if y < y_star { -2.0 } else { 0.0 };
        self.q = solve_landau_cusp_branch(h, self.q);
        self.q
    }

    #[inline]
    pub fn activation(&self) -> f64 { (0.5 * (self.q + 1.0)).clamp(0.0, 1.0) }
}

/// Solves q^3 - q - (2/(3*sqrt(3))) * h = 0 and selects the stable minimum nearest q_prev.
pub fn solve_landau_cusp_branch(h: f64, q_prev: f64) -> f64 {
    let c = LANDAU_CUSP_FACTOR * h;
    if h.abs() < 1.0 {
        let theta = h.clamp(-1.0, 1.0).acos() / 3.0;
        let scale = 2.0 / 3.0_f64.sqrt();
        let r_pos = scale * theta.cos();
        let r_neg = scale * (theta + core::f64::consts::TAU / 3.0).cos();
        if (r_pos - q_prev).abs() <= (r_neg - q_prev).abs() { r_pos } else { r_neg }
    } else {
        let disc = (0.25 * c * c - 1.0 / 27.0).max(0.0).sqrt();
        (0.5 * c + disc).cbrt() + (0.5 * c - disc).cbrt()
    }
}

/// 5-phase stick-breaking simplex pi_t in Delta^4 with priority P4 > P2 > P3 > P5 > P1.
#[derive(Debug, Clone)]
pub struct PhaseSwitcher {
    pub gate_p4_chaos: SchmittGate,
    pub gate_p2_saddle: SchmittGate,
    pub gate_p3_basin: SchmittGate,
    pub gate_p5_swarm: SchmittGate,
    pub prev_escape_mass: f64,
    pub best_loss_at_escape: f64,
}

impl Default for PhaseSwitcher {
    fn default() -> Self {
        Self {
            gate_p4_chaos: SchmittGate::default(),
            gate_p2_saddle: SchmittGate::default(),
            gate_p3_basin: SchmittGate::default(),
            gate_p5_swarm: SchmittGate::default(),
            prev_escape_mass: 0.0,
            best_loss_at_escape: f64::INFINITY,
        }
    }
}

impl PhaseSwitcher {
    /// Evaluates pi = [P1_local, P2_saddle, P3_basin, P4_chaos, P5_swarm] and Schedule-Free reset.
    pub fn step(&mut self, obs: PhaseObservables, current_loss: f64) -> ([f64; 5], bool) {
        let k_f = (obs.window_k.max(1)) as f64;
        let m_f = (obs.swarm_size.max(1)) as f64;
        // Multiplicative/logical gate on frenet_coherence <= 0: smooth curved hairpin (tau > 0)
        // NEVER leaks into P4_chaos regardless of how negative chaos_chi becomes!
        let chaos_signal = if obs.frenet_coherence <= 0.0 && obs.chaos_chi < -1.0 {
            -(obs.chaos_chi + 1.0) * (-obs.frenet_coherence).max(f64::EPSILON)
        } else {
            -1.0
        };
        self.gate_p4_chaos.update(chaos_signal, 0.0);
        self.gate_p2_saddle.update(-obs.rayleigh_cos, 0.0);
        let rho = if obs.progress_rho.is_finite() { obs.progress_rho.clamp(-10.0, 10.0) } else { 0.0 };
        let gr = if obs.grad_ratio.is_finite() { obs.grad_ratio.clamp(0.0, 10.0) } else { 1.0 };
        let stall = (0.5 - rho) + (1.0 - gr).max(0.0);
        self.gate_p3_basin.update(stall, k_f.sqrt().recip());
        self.gate_p5_swarm.update(1.0 / (1.0 + m_f.sqrt()) - obs.ess_fraction, 0.0);

        let p4 = self.gate_p4_chaos.activation();
        let rem1 = (1.0 - p4).max(0.0);
        let p2 = rem1 * self.gate_p2_saddle.activation();
        let rem2 = (rem1 - p2).max(0.0);
        let p3 = rem2 * self.gate_p3_basin.activation();
        let rem3 = (rem2 - p3).max(0.0);
        let p5 = rem3 * self.gate_p5_swarm.activation();
        let p1 = (rem3 - p5).max(0.0);

        let escape_mass = p2 + p3 + p5;
        let basin_reset =
            self.prev_escape_mass > 0.5 && escape_mass <= 0.5 && current_loss < self.best_loss_at_escape;
        if escape_mass > 0.5 {
            self.best_loss_at_escape = self.best_loss_at_escape.min(current_loss);
        } else if basin_reset {
            self.best_loss_at_escape = current_loss;
        }
        self.prev_escape_mass = escape_mass;
        ([p1, p2, p3, p4, p5], basin_reset)
    }
}
