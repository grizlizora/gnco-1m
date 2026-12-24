"""On-device PyTorch FusedTorchState dataclass (split for K1 <= 135L compliance)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FusedTorchState:
    """On-device PyTorch state for zero-CPU-copy 2-pass compact-Gram SignedSecant + Zhang-Hager."""

    p: Any
    x_sf_avg: Any
    g_prev: Any
    s_prev: Any
    s_prev2: Any
    n_prev: Any
    net_disp: Any
    s_buf: Any
    y_buf: Any
    g_ss: Any
    g_sy: Any
    g_yy: Any
    valid_mask: Any
    path_len: float = 0.0
    win_steps: int = 0
    has_n: bool = False
    head: int = 0
    count: int = 0
    gamma_0: float = 1.0
    eta: float = 0.0
    alpha_pre: float = 1.0
    f_prev: float = float("inf")
    f_ref: float = 0.0
    last_energy: float = 0.0
    reservoir_b: float = 0.0
    zh_q: float = 1.0
    wall_tau_g: float = 0.0
    wall_l: float = 0.0
    wall_r_cap: float = float("inf")
    sf_count: int = 1
    order: list[int] = field(default_factory=list)
    p4_q: float = -1.0
    p4_mean: float = 0.0
    p4_m2: float = 0.0
    p4_cnt: int = 0
    step: int = 0
    steps_since_escape: int = 0
    k_min_escape: int = 8
    max_rank: int = 6
    _tri_partials: Any = None
    _tri_scalars: Any = None
