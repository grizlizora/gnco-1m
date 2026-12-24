"""Upgrade 3: Quantum-Atomic Escape Portfolio Allocator with Physarum conductance & UCB1."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


class _ArmBudgetExhausted(Exception):
    """Internal control-flow guard raised when an escape arm reaches its locked sub-budget."""


def routing_prior_for_arm(arm: int, routing_weights: tuple[float, ...]) -> float:
    """Maps Gap 9 10-dim routing vector to arm prior r_tilde in [0.1, 1.0]."""
    if len(routing_weights) < 10:
        return 0.5
    if arm == 2:  # Gap 2 Mountain Pass (GAD_WTM + LanczosHVP)
        raw = 0.5 * (routing_weights[4] + routing_weights[2])
    elif arm == 3:  # Gap 3 G-SOD Lift + Sobol WKB HJB (BlockSplit + LanczosHVP)
        raw = 0.5 * (routing_weights[6] + routing_weights[2])
    elif arm == 4:  # Gap 4/8 FiberSwarm + WFR-ESS + DPP + Ladder (WFR_CBO)
        raw = routing_weights[5]
    elif arm == 5:  # Gap 5 Kibble-Zurek Cardano Homotopy Fold (Homotopy)
        raw = routing_weights[3]
    else:
        raw = 0.5
    return max(0.1, min(1.0, float(raw)))


@dataclass
class PortfolioAllocator:
    """Two-Phase Quantum-Atomic portfolio allocator across escape arms A = {2, 3, 4, 5}."""

    conductance: dict[int, float] = field(default_factory=lambda: {2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5})
    pulls: dict[int, int] = field(default_factory=lambda: {2: 0, 3: 0, 4: 0, 5: 0})
    wait: dict[int, int] = field(default_factory=lambda: {2: 0, 3: 0, 4: 0, 5: 0})
    mp_deflate: list[Any] = field(default_factory=list)

    def score(self, arm: int, routing_weights: tuple[float, ...]) -> float:
        """U_a = r_tilde_a * D_a * (1 + W_a) + sqrt(2 * ln(N_tot + 2) / (N_a + 1))."""
        r_prior = routing_prior_for_arm(arm, routing_weights)
        n_tot = sum(self.pulls.values())
        ucb = math.sqrt(2.0 * math.log(n_tot + 2.0) / (self.pulls[arm] + 1.0))
        return r_prior * self.conductance[arm] * (1.0 + self.wait[arm]) + ucb

    def plan(
        self,
        eligible: list[int],
        routing_weights: tuple[float, ...],
        avail: int,
        min_costs: dict[int, int],
        max_caps: dict[int, int],
    ) -> list[tuple[int, int, int]]:
        """Phase I locks atomic floor q_a^min per fitting arm; Phase II splits surplus by U_a.
        Returns ordered [(arm, q_floor, q_max), ...]."""
        affordable = [a for a in eligible if min_costs[a] <= avail]
        if not affordable:
            return []
        scores = {a: self.score(a, routing_weights) for a in affordable}
        ranked = sorted(affordable, key=lambda a: (-scores[a], a))

        # Phase I: atomic floor reservation BEFORE any arm expands
        selected: list[int] = []
        floor_alloc: dict[int, int] = {}
        rem = avail
        for arm in ranked:
            q_min = min_costs[arm]
            if q_min <= rem:
                selected.append(arm)
                floor_alloc[arm] = q_min
                rem -= q_min
            else:
                self.wait[arm] += 1

        # Phase II: proportional surplus distribution up to max_caps
        max_alloc = dict(floor_alloc)
        if rem > 0 and selected:
            headroom = {a: max(0, max_caps[a] - floor_alloc[a]) for a in selected}
            score_sum = sum(scores[a] for a in selected if headroom[a] > 0)
            if score_sum > 0.0:
                for arm in selected:
                    if headroom[arm] <= 0 or rem <= 0:
                        continue
                    share = min(headroom[arm], rem, int(math.floor(rem * scores[arm] / score_sum)))
                    max_alloc[arm] += share
                    rem -= share
            for arm in selected:
                if rem <= 0:
                    break
                extra = min(max(0, max_caps[arm] - max_alloc[arm]), rem)
                max_alloc[arm] += extra
                rem -= extra

        return [(arm, floor_alloc[arm], max_alloc[arm]) for arm in selected]

    def record_outcome(self, arm: int, improved: bool, evals_used: int) -> None:
        """Updates pull counts, resets wait, and adjusts Physarum conductance D_a in [0.25, 1.0]."""
        self.pulls[arm] += 1
        self.wait[arm] = 0
        d_cur = self.conductance[arm]
        if improved:
            eff = 1.0 / max(1.0, math.log2(max(evals_used, 1) + 1.0))
            self.conductance[arm] = min(1.0, d_cur + 0.35 * eff * (1.0 - d_cur) + 0.1)
        else:
            self.conductance[arm] = max(0.25, 0.8 * d_cur + 0.05)
