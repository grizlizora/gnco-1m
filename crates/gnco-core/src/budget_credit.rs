//! Gap 8 + Upgrade 3: Neuro-Thermodynamic Credit Accumulator with hvp_cost-synchronized tiers.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeTier {
    Tier0ZeroCost = 0,
    Tier1CheapProbe = 1,
    Tier2SubspaceEscape = 2,
    Tier3GlobalLifting = 3,
}

#[derive(Debug, Clone)]
pub struct CreditAccumulator {
    pub eps_ovh: f64,
    pub b_max: f64,
    pub balance: f64,
    pub base_steps: u64,
    pub extra_cost_spent: f64,
    pub last_roc: f64,
    pub current_tier: ComputeTier,
}

impl CreditAccumulator {
    pub fn new(eps_ovh: f64, b_max: f64) -> Self {
        let eps = if eps_ovh.is_finite() { eps_ovh.max(0.0) } else { 0.0 };
        let cap = if b_max.is_finite() { b_max.max(eps) } else { eps };
        Self {
            eps_ovh: eps, b_max: cap, balance: 0.0, base_steps: 0,
            extra_cost_spent: 0.0, last_roc: 0.0, current_tier: ComputeTier::Tier0ZeroCost,
        }
    }

    pub fn tick_base_step(&mut self) {
        self.base_steps += 1;
        self.balance = (self.balance + self.eps_ovh).min(self.b_max);
    }

    #[inline]
    pub fn can_afford(&self, cost: f64) -> bool {
        cost.is_finite() && cost >= 0.0 && self.balance >= cost
    }

    #[inline]
    pub fn max_affordable_evals(&self) -> usize {
        if self.balance.is_finite() && self.balance >= 1.0 { self.balance.floor() as usize } else { 0 }
    }

    /// Upgrade 3: Synchronized tier threshold as a function of hvp_cost (1=AD HVP, 2=FD-HVP)
    /// so Gap 5 is always affordable at Tier 1 and Tier 3 never exceeds b_max.
    #[inline]
    pub fn min_tier_cost(&self, hvp_cost: usize) -> usize {
        let h = hvp_cost.max(1);
        let cap = (self.b_max.floor() as usize).max(2);
        match self.current_tier {
            ComputeTier::Tier0ZeroCost => 2,
            ComputeTier::Tier1CheapProbe => (3 * h + 2).min(cap),
            ComputeTier::Tier2SubspaceEscape => (5 * h + 3).min(cap),
            ComputeTier::Tier3GlobalLifting => (8 * h + 10).min(cap),
        }
    }

    pub fn try_spend(&mut self, cost: f64, expected_tier: ComputeTier) -> bool {
        if !self.can_afford(cost) { return false; }
        self.balance = (self.balance - cost).max(0.0);
        self.extra_cost_spent += cost;
        self.current_tier = expected_tier;
        true
    }

    pub fn debit_escape(&mut self, actual_evals: f64, f_before: f64, f_after: f64) -> ComputeTier {
        let cost = if actual_evals.is_finite() { actual_evals.max(0.0) } else { 0.0 };
        self.balance = (self.balance - cost).max(0.0);
        self.extra_cost_spent += cost;
        let improvement = if f_before.is_finite() && f_after.is_finite() { f_before - f_after } else { 0.0 };
        self.record_outcome(improvement, cost)
    }

    pub fn record_outcome(&mut self, delta_f_improvement: f64, cost_spent: f64) -> ComputeTier {
        let roc = if cost_spent.is_finite() && cost_spent > 0.0 && delta_f_improvement.is_finite() {
            delta_f_improvement / cost_spent
        } else { 0.0 };
        self.last_roc = roc;
        self.current_tier = if roc <= 0.0 {
            match self.current_tier {
                ComputeTier::Tier0ZeroCost => ComputeTier::Tier1CheapProbe,
                ComputeTier::Tier1CheapProbe => ComputeTier::Tier2SubspaceEscape,
                ComputeTier::Tier2SubspaceEscape => ComputeTier::Tier3GlobalLifting,
                ComputeTier::Tier3GlobalLifting => ComputeTier::Tier0ZeroCost,
            }
        } else {
            ComputeTier::Tier0ZeroCost
        };
        self.current_tier
    }

    pub fn amortized_ratio(&self) -> f64 {
        if self.base_steps == 0 { 1.0 } else { 1.0 + self.extra_cost_spent / (self.base_steps as f64) }
    }
}
