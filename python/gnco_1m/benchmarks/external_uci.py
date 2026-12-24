"""Real open UCI ML datasets (digits & breast_cancer) 2-layer MLP cross-entropy benchmark."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

import numpy as np

from gnco_1m.benchmarks.baselines import run_adamw, run_lbfgs, run_sgd_momentum
from gnco_1m.benchmarks.baselines_sota import run_muon, run_schedule_free
from gnco_1m.contracts import FloatArray, OptimizerConfig
from gnco_1m.optimizer import GNCO1M

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
_METHODS = ("GNCO-1M", "L-BFGS", "AdamW", "Muon", "Schedule-Free", "SGD+Momentum")


def _unpack_mlp(w: FloatArray, d_in: int, h: int, n_cls: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i1, i2, i3 = d_in * h, d_in * h + h, d_in * h + h + h * n_cls
    return w[:i1].reshape(d_in, h), w[i1:i2], w[i2:i3].reshape(h, n_cls), w[i3 : i3 + n_cls]


def _mlp_loss_grad(
    w: FloatArray, x_tr: np.ndarray, y_tr: np.ndarray, d_in: int, h: int, n_cls: int, wd: float = 1e-4,
) -> tuple[float, FloatArray]:
    w1, b1, w2, b2 = _unpack_mlp(w, d_in, h, n_cls)
    a1 = np.tanh(x_tr @ w1 + b1)
    logits = a1 @ w2 + b2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs, n = exp_l / np.sum(exp_l, axis=1, keepdims=True), x_tr.shape[0]
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_tr], 1e-15, 1.0))) + 0.5 * wd * float(np.dot(w, w)))
    dl = probs
    dl[np.arange(n), y_tr] -= 1.0
    dl /= float(n)
    gw2, gb2 = a1.T @ dl, np.sum(dl, axis=0)
    da1 = (dl @ w2.T) * (1.0 - a1 * a1)
    gw1, gb1 = x_tr.T @ da1, np.sum(da1, axis=0)
    return loss, np.ascontiguousarray(np.concatenate([gw1.ravel(), gb1, gw2.ravel(), gb2]) + wd * w, dtype=np.float64)


def _mlp_accuracy(w: FloatArray, x_te: np.ndarray, y_te: np.ndarray, d_in: int, h: int, n_cls: int) -> float:
    w1, b1, w2, b2 = _unpack_mlp(w, d_in, h, n_cls)
    preds = np.argmax(np.tanh(x_te @ w1 + b1) @ w2 + b2, axis=1)
    return 100.0 * float(np.mean(preds == y_te))


def _run_seed(
    x_all: np.ndarray, y_all: np.ndarray, n_cls: int, hidden: int,
    seed: int, max_evals: int, b_shapes: list[tuple[int, int]],
) -> tuple[dict[str, float], dict[str, float]]:
    from sklearn.model_selection import train_test_split

    d_in = int(x_all.shape[1])
    dim = d_in * hidden + hidden + hidden * n_cls + n_cls
    x_tr, x_te, y_tr, y_te = train_test_split(x_all, y_all, test_size=0.2, stratify=y_all, random_state=seed)
    mu, sd_raw = np.mean(x_tr, axis=0), np.std(x_tr, axis=0)
    sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    rng = np.random.default_rng(seed + 100)
    x0 = np.ascontiguousarray(rng.standard_normal(dim) * np.sqrt(2.0 / max(d_in + hidden, 1)), dtype=np.float64)
    cfg = OptimizerConfig(seed=seed, max_evals=max_evals, wall_clock_cap_s=5.0)
    runners: dict[str, Callable[[Callable[[FloatArray], tuple[float, FloatArray]]], Any]] = {
        "GNCO-1M": lambda fg: GNCO1M(cfg).minimize(fg, x0, block_shapes=b_shapes),
        "L-BFGS": lambda fg: run_lbfgs(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0),
        "AdamW": lambda fg: run_adamw(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0),
        "Muon": lambda fg: run_muon(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0, block_shapes=b_shapes),
        "Schedule-Free": lambda fg: run_schedule_free(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0),
        "SGD+Momentum": lambda fg: run_sgd_momentum(fg, x0, max_evals=max_evals, wall_clock_cap_s=5.0),
    }
    seed_loss: dict[str, float] = {}
    seed_acc: dict[str, float] = {}
    for m, fn in runners.items():
        best: list[Any] = [float("inf"), x0.copy()]

        def _fg(w: FloatArray, _b: list[Any] = best) -> tuple[float, FloatArray]:
            fv, gv = _mlp_loss_grad(w, x_tr, y_tr, d_in, hidden, n_cls)
            if fv < _b[0]:
                _b[0], _b[1] = fv, np.asarray(w, dtype=np.float64).copy()
            return fv, gv

        fn(_fg)
        seed_loss[m], seed_acc[m] = float(best[0]), _mlp_accuracy(best[1], x_te, y_te, d_in, hidden, n_cls)
    return seed_loss, seed_acc


def _eval_dataset(
    name: str, x_all: np.ndarray, y_all: np.ndarray, n_cls: int, hidden: int, seeds: range, max_evals: int,
) -> dict[str, Any]:
    d_in = int(x_all.shape[1])
    b_shapes = [(d_in, hidden), (1, hidden), (hidden, n_cls), (1, n_cls)]
    losses: dict[str, list[float]] = {m: [] for m in _METHODS}
    accs: dict[str, list[float]] = {m: [] for m in _METHODS}
    for seed in seeds:
        sl, sa = _run_seed(x_all, y_all, n_cls, hidden, seed, max_evals, b_shapes)
        for m in _METHODS:
            losses[m].append(sl[m])
            accs[m].append(sa[m])
    summary = {
        m: {
            "train_loss_mean": round(float(np.mean(losses[m])), 6),
            "train_loss_std": round(float(np.std(losses[m])), 6),
            "test_acc_mean_pct": round(float(np.mean(accs[m])), 2),
            "test_acc_std_pct": round(float(np.std(accs[m])), 2),
        }
        for m in _METHODS
    }
    return {
        "dataset": name, "n_samples": int(x_all.shape[0]), "n_features": d_in, "n_classes": n_cls,
        "mlp_dim": d_in * hidden + hidden + hidden * n_cls + n_cls, "seeds": len(seeds),
        "max_evals": max_evals, "methods": summary,
    }


def run_uci_benchmark(n_seeds: int = 5, max_evals: int = 80) -> dict[str, Any]:
    """Runs real UCI digits (1797x64, 10-class) & breast_cancer (569x30, binary) 2-layer MLP."""
    if not HAS_SKLEARN:
        return {"skipped": "sklearn_not_installed"}
    import sklearn
    from sklearn.datasets import load_breast_cancer, load_digits

    dig, bc, seeds = load_digits(), load_breast_cancer(), range(n_seeds)
    d1, t1 = np.asarray(dig.data, dtype=np.float64), np.asarray(dig.target, dtype=np.int64)
    d2, t2 = np.asarray(bc.data, dtype=np.float64), np.asarray(bc.target, dtype=np.int64)
    return {
        "suite": "uci_mlp", "sklearn_version": str(getattr(sklearn, "__version__", "unknown")),
        "zero_posthoc_offset": True,
        "datasets": [
            _eval_dataset("uci_digits", d1, t1, 10, 16, seeds, max_evals),
            _eval_dataset("uci_breast_cancer", d2, t2, 2, 16, seeds, max_evals),
        ],
    }
