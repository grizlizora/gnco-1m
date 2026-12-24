"""Subspace-masked SPSA variance reducer: Physarum pruning, NIS-Joseph & Lattice Gauge Shifting."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import numpy as np

from gnco_1m.contracts import FloatArray

__all__ = ["SubspaceSpsaController", "nis_joseph_variance_update", "physarum_conductance_mask"]


def physarum_conductance_mask(grad_ema_abs: FloatArray, iters: int = 4) -> np.ndarray:
    """Zero-magic-constant scale-free Physarum conductance pruning with Jaccard early-stop."""
    g = np.abs(np.asarray(grad_ema_abs, dtype=np.float64)).ravel()
    n = int(g.size)
    if n == 0:
        return np.zeros(0, dtype=bool)
    g_clean = np.where(np.isfinite(g), g, 0.0)
    g_max = float(np.max(g_clean))
    if not math.isfinite(g_max) or g_max <= 0.0:
        return np.ones(n, dtype=bool)
    w = g_clean / g_max
    d = np.ones(n, dtype=np.float64)
    prev_mask = np.ones(n, dtype=bool)
    mask = prev_mask
    for _ in range(max(1, int(iters))):
        q = d * w
        q_max = float(np.max(q))
        if not math.isfinite(q_max) or q_max <= 0.0:
            break
        d = 0.5 * (d + q / q_max)
        mask = d >= float(np.mean(d))
        inter = int(np.sum(mask & prev_mask))
        union = int(np.sum(mask | prev_mask))
        if union > 0 and inter == union:
            break
        prev_mask = mask
    if not bool(np.any(mask)):
        mask = np.zeros(n, dtype=bool)
        mask[int(np.argmax(g_clean))] = True
    return mask


def nis_joseph_variance_update(
    p_var: float, r_obs: float, innov: float, gamma: float = 1.0,
) -> tuple[float, float]:
    """NIS-adaptive Joseph-form scalar variance update (strictly positive & overflow-safe)."""
    pf, rf, gf = float(p_var), float(r_obs), float(gamma)
    p = max(pf, 1e-18) if math.isfinite(pf) else 1.0
    r = max(rf, 1e-18) if math.isfinite(rf) else 1.0
    gam = max(gf, 0.0) if math.isfinite(gf) else 1.0
    abs_in = abs(float(innov))
    nis = 1e12 if (not math.isfinite(abs_in) or abs_in > 1e150) else (abs_in * abs_in) / (p + r)
    scale = min(max(1.0 + gam * max(nis - 1.0, 0.0), 1.0), 12.0)
    r_eff = r * scale
    k_gain = p / (p + r_eff)
    p_new = ((1.0 - k_gain) ** 2) * p + (k_gain ** 2) * r_eff
    return max(p_new, 1e-18), k_gain


class SubspaceSpsaController:
    """Physarum + Quorum active frontier with 7/8 masked steps & 1/8 full-space Lattice Gauge probe."""

    def __init__(
        self,
        dim: int,
        seed: int = 42,
        probe_period: int = 8,
        ema_beta: float = 0.8,
        quorum_window: int = 4,
    ) -> None:
        self.dim = int(dim)
        self.probe_period = max(2, int(probe_period))
        self.ema_beta = min(max(float(ema_beta), 0.0), 0.99)
        self.rng = np.random.default_rng(int(seed) ^ 0x9E3779B9)
        self.grad_ema: FloatArray = np.zeros(self.dim, dtype=np.float64)
        self.active_mask: np.ndarray = np.ones(self.dim, dtype=bool)
        self._support_hist: deque[np.ndarray] = deque(maxlen=max(1, int(quorum_window)))
        self.p_var: float = 1.0
        self.r_obs: float = 1.0
        self.last_alpha: float = max(1.0 - self.ema_beta, 0.05)
        self.step_idx: int = 0

    def sample_delta(self) -> tuple[FloatArray, bool]:
        """Samples full Rademacher on initial warmup & every probe_period-th step, masked otherwise."""
        is_full = (self.step_idx < 2) or ((self.step_idx % self.probe_period) == 0)
        signs = self.rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=self.dim)
        if is_full or not bool(np.any(self.active_mask)):
            return np.ascontiguousarray(signs, dtype=np.float64), True
        delta = np.where(self.active_mask, signs, 0.0)
        return np.ascontiguousarray(delta, dtype=np.float64), False

    def observe_grad(self, raw_grad: FloatArray, is_full_probe: bool) -> np.ndarray:
        """Updates NIS-Joseph filtered signed grad_ema and Physarum+Quorum active frontier."""
        g_vec = np.asarray(raw_grad, dtype=np.float64).ravel()
        g_vec = np.where(np.isfinite(g_vec), g_vec, 0.0)
        innov = float(np.linalg.norm(g_vec - self.grad_ema)) / math.sqrt(max(self.dim, 1))
        q_proc = 0.05 * self.r_obs
        self.p_var, k_gain = nis_joseph_variance_update(self.p_var + q_proc, self.r_obs, innov)
        alpha = min(max(1.0 - self.ema_beta, 0.05), max(k_gain, 0.05))
        self.last_alpha = alpha
        if is_full_probe:
            self.grad_ema = (1.0 - alpha) * self.grad_ema + alpha * g_vec
        else:
            updated = (1.0 - alpha) * self.grad_ema + alpha * g_vec
            self.grad_ema = np.where(self.active_mask, updated, (1.0 - alpha) * self.grad_ema)
        pmask = physarum_conductance_mask(np.abs(self.grad_ema))
        self._support_hist.append(pmask)
        quorum = np.zeros(self.dim, dtype=np.int32)
        for m in self._support_hist:
            quorum += m.astype(np.int32)
        min_votes = 1 if len(self._support_hist) <= 2 else 2
        self.active_mask = np.asarray(pmask | (quorum >= min_votes), dtype=bool)
        self.step_idx += 1
        return self.active_mask

    def estimate_grad(
        self, fun: Callable[[FloatArray], float], x: FloatArray, h: float | None = None,
    ) -> FloatArray:
        """2-eval central-difference SPSA gradient using Lattice Gauge Shifting."""
        delta, is_full = self.sample_delta()
        step_h = (
            float(np.finfo(np.float64).eps ** (1.0 / 3.0)) * max(1.0, float(np.linalg.norm(x)))
            if h is None
            else float(h)
        )
        fp = float(fun(x + step_h * delta))
        fm = float(fun(x - step_h * delta))
        raw_g = np.ascontiguousarray(((fp - fm) / (2.0 * step_h)) * delta, dtype=np.float64)
        self.observe_grad(raw_g, is_full)
        return raw_g
