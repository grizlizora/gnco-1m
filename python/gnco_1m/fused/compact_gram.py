"""Pure algebraic Byrd-Nocedal-Schnabel 2r x 2r compact Gram-cached SignedSecantMetric."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


def relativistic_scale_factor_py(k_target: float, q: float, v: float, c_speed: float, u: float = 2.0**-52) -> float:
    """Exact algebraic beta solving K(beta * p; B) == k_target identically."""
    if k_target <= 0.0 or q <= 0.0 or not (math.isfinite(k_target) and math.isfinite(q) and math.isfinite(v)):
        return 0.0
    c = max(c_speed, u)
    r = k_target / q
    rad = 2.0 * r + r * r * (max(v, 0.0) / (c * c))
    return math.sqrt(rad) if (math.isfinite(rad) and rad > 0.0) else 0.0


def cauchy_schwarz_v_guard(v_raw: float, q: float, p_sq: float, u: float = 2.0**-52) -> float:
    """Guards ||B p||^2 >= <p, B p>^2 / max(||p||^2, u) against FP32/BF16 cancellation."""
    floor_v = (q * q) / max(p_sq, u) if p_sq > u else 0.0
    return max(v_raw, floor_v, 0.0)


def frenet_coherence_step(
    s_dot_s: float, s_dot_prev: float, prev_sq: float, s_dot_nprev: float, u: float = 2.0**-52
) -> tuple[float, float]:
    """Exact Frenet identity tau = <s_t, n_{k-1}> / (||s_t|| * sqrt(1 - c^2))."""
    sn, pn = math.sqrt(max(s_dot_s, 0.0)), math.sqrt(max(prev_sq, 0.0))
    if sn <= u or pn <= u:
        return 1.0, 0.0
    c = max(-1.0, min(1.0, s_dot_prev / (sn * pn)))
    sin_th = math.sqrt(max(1.0 - c * c, 0.0))
    if sin_th <= math.sqrt(u):
        return (1.0 if c >= 0.0 else -1.0), c
    return max(-1.0, min(1.0, s_dot_nprev / (sn * sin_th))), c


def build_compact_m(g_sy: F64, g_yy: F64, gamma_0: float, order: list[int], u: float = 2.0**-52) -> F64:
    """Builds exact 2r x 2r Byrd-Nocedal-Schnabel M_t via symmetric R_hat = D^{-1/2} R D^{-1/2}."""
    r = len(order)
    if r == 0:
        return np.zeros((0, 0), dtype=np.float64)
    idx = np.asarray(order, dtype=np.int64)
    r_mat = np.triu(g_sy[np.ix_(idx, idx)])
    d_diag = np.maximum(np.diag(r_mat), u)
    inv_sd = 1.0 / np.sqrt(d_diag)
    r_hat = (inv_sd[:, None] * r_mat) * inv_sd[None, :]
    r_inv = (inv_sd[:, None] * np.linalg.solve(r_hat, np.eye(r, dtype=np.float64))) * inv_sd[None, :]
    w1 = r_inv.T @ (np.diag(d_diag) + gamma_0 * g_yy[np.ix_(idx, idx)]) @ r_inv
    m_mat = np.zeros((2 * r, 2 * r), dtype=np.float64)
    m_mat[:r, :r], m_mat[:r, r:], m_mat[r:, :r] = w1, -gamma_0 * r_inv.T, -gamma_0 * r_inv
    return m_mat


@dataclass
class CompactGramState:
    """Compact ring-buffered SignedSecantMetric caching 2r x 2r Gram blocks."""

    s_buf: F64
    y_buf: F64
    g_ss: F64
    g_sy: F64
    g_yy: F64
    head: int
    count: int
    gamma_0: float
    max_rank: int = 6

    @classmethod
    def zeros(cls, dim: int, max_rank: int = 6) -> CompactGramState:
        if not (1 <= max_rank <= 8):
            raise ValueError("max_rank must be in [1, 8]")
        z_b, z_g = np.zeros((max_rank, dim), dtype=np.float64), np.zeros((max_rank, max_rank), dtype=np.float64)
        return cls(z_b.copy(), z_b.copy(), z_g.copy(), z_g.copy(), z_g.copy(), 0, 0, 1.0, max_rank)

    def active_order(self) -> list[int]:
        if self.count < self.max_rank:
            return list(range(self.count))
        return [(self.head + k) % self.max_rank for k in range(self.max_rank)]


def push_compact_gram(state: CompactGramState, s: F64, y: F64, u: float = 2.0**-52, tau_glass: float = 0.0) -> bool:
    """Pushes (s, y) with polar-damped reflection & anharmonicity-gated geometric BB1/BB2."""
    s_sq, y_sq = float(np.dot(s, s)), float(np.dot(y, y))
    if s_sq <= u or y_sq <= u:
        return False
    sigma, denom = float(np.dot(s, y)), math.sqrt(s_sq * y_sq)
    if denom <= u:
        return False
    cos_t = max(-1.0, min(1.0, sigma / denom))
    if cos_t > math.sqrt(u):
        y_tilde, sig_t = y.copy(), sigma
    elif -cos_t > u**0.25:
        lam, c2 = sigma / s_sq, cos_t * cos_t
        y_tilde, sig_t = (1.0 - c2) * abs(lam) * s + c2 * (y - 2.0 * lam * s), abs(sigma)
    else:
        return False
    yt_sq = float(np.dot(y_tilde, y_tilde))
    if sig_t <= u * math.sqrt(s_sq * yt_sq) or yt_sq <= u:
        return False
    sl = state.head
    state.s_buf[sl], state.y_buf[sl] = s, y_tilde
    ss_c, sy_c, ys_c, yy_c = state.s_buf @ s, state.s_buf @ y_tilde, state.y_buf @ s, state.y_buf @ y_tilde
    state.g_ss[:, sl] = state.g_ss[sl, :] = ss_c
    state.g_sy[:, sl], state.g_sy[sl, :] = sy_c, ys_c
    state.g_yy[:, sl] = state.g_yy[sl, :] = yy_c
    state.head, state.count = (sl + 1) % state.max_rank, min(state.count + 1, state.max_rank)
    w_c = 0.5 * cos_t * cos_t * (1.0 - max(0.0, min(1.0, tau_glass)))
    g_bb1, g_bb2 = max(s_sq / sig_t, u), max(sig_t / yt_sq, u)
    state.gamma_0 = max(math.exp(w_c * math.log(g_bb1) + (1.0 - w_c) * math.log(g_bb2)), u)
    return True


def apply_compact_b(state: CompactGramState, w: F64, u: float = 2.0**-52) -> tuple[F64, float, float]:
    """Evaluates B_t w = gamma_0 w + U M (U^T w) and returns (Bw, <w, Bw>, guarded ||Bw||^2)."""
    order, w_sq = state.active_order(), float(np.dot(w, w))
    if not order:
        return state.gamma_0 * w, state.gamma_0 * w_sq, (state.gamma_0**2) * w_sq
    idx, r = np.asarray(order, dtype=np.int64), len(order)
    u_s, u_y = state.s_buf[idx], state.y_buf[idx]
    m_mat = build_compact_m(state.g_sy, state.g_yy, state.gamma_0, order, u)
    uw = np.concatenate([u_s @ w, u_y @ w])
    z = m_mat @ uw
    bw = state.gamma_0 * w + (z[:r] @ u_s) + (z[r:] @ u_y)
    q_val = max(state.gamma_0 * w_sq + float(np.dot(uw, z)), 0.0)
    g_u = np.block([[state.g_ss[np.ix_(idx, idx)], state.g_sy[np.ix_(idx, idx)]],
                    [state.g_sy[np.ix_(idx, idx)].T, state.g_yy[np.ix_(idx, idx)]]])
    v_raw = (state.gamma_0**2) * w_sq + 2.0 * state.gamma_0 * float(np.dot(uw, z)) + float(z @ g_u @ z)
    return bw, q_val, cauchy_schwarz_v_guard(v_raw, q_val, w_sq, u)
