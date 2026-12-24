"""Tier 1 ML / AlgoPerf-compatible workload hooks (NanoGPT mini & CIFAR-10-shape Conv/MLP)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnco_1m.benchmarks.landscapes import BenchmarkProblem
from gnco_1m.contracts import FloatArray


@dataclass(frozen=True)
class AlgoPerfWorkload:
    """AlgoPerf-compatible workload interface with deterministic synthetic/real data hooks."""

    name: str
    problem: BenchmarkProblem
    target_metric: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return np.asarray(ex / np.sum(ex, axis=-1, keepdims=True), dtype=np.float64)


def make_nanogpt_mini_workload(
    vocab_size: int = 16, seq_len: int = 8, d_model: int = 12, seed: int = 42
) -> AlgoPerfWorkload:
    """Mini causal attention + linear head next-token cross-entropy workload (exact AD grad)."""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=(seq_len + 1,))
    inp_oh = np.eye(vocab_size, dtype=np.float64)[tokens[:-1]]  # (T, V)
    tgt_oh = np.eye(vocab_size, dtype=np.float64)[tokens[1:]]   # (T, V)
    # Parameters: W_emb (V, D) + W_q (D, D) + W_head (D, V)
    s1 = vocab_size * d_model
    s2 = s1 + d_model * d_model
    dim = s2 + d_model * vocab_size
    x0 = rng.standard_normal(dim) * 0.15
    causal = np.triu(np.full((seq_len, seq_len), -1e9), k=1)

    def fg(theta: FloatArray) -> tuple[float, FloatArray]:
        w_emb = theta[:s1].reshape(vocab_size, d_model)
        w_q = theta[s1:s2].reshape(d_model, d_model)
        w_head = theta[s2:].reshape(d_model, vocab_size)
        h = inp_oh @ w_emb  # (T, D)
        q = h @ w_q
        scores = (q @ h.T) / np.sqrt(d_model) + causal
        attn = _softmax(scores)
        ctx = attn @ h + h
        logits = ctx @ w_head
        probs = _softmax(logits)
        loss = float(-np.mean(np.sum(tgt_oh * np.log(np.maximum(probs, 1e-12)), axis=-1)))

        d_logits = (probs - tgt_oh) / seq_len
        g_head = ctx.T @ d_logits
        d_ctx = d_logits @ w_head.T
        d_attn = d_ctx @ h.T
        d_scores = attn * (d_attn - np.sum(d_attn * attn, axis=-1, keepdims=True))
        d_q = (d_scores @ h) / np.sqrt(d_model)
        g_q = h.T @ d_q
        d_h = d_ctx + attn.T @ d_ctx + d_q @ w_q.T + (d_scores.T @ q) / np.sqrt(d_model)
        g_emb = inp_oh.T @ d_h
        grad = np.concatenate([g_emb.ravel(), g_q.ravel(), g_head.ravel()])
        return loss, np.ascontiguousarray(grad, dtype=np.float64)

    shapes = ((vocab_size, d_model), (d_model, d_model), (d_model, vocab_size))
    prob = BenchmarkProblem("nanogpt_mini", dim, fg, x0, 0.0, None, shapes)
    return AlgoPerfWorkload("nanogpt_mini", prob, target_metric=1.0)


def make_cifar10_mini_workload(
    n_samples: int = 32, in_dim: int = 48, hidden: int = 16, n_classes: int = 10, seed: int = 42
) -> AlgoPerfWorkload:
    """Mini CIFAR-10-style 2-layer tanh network cross-entropy workload (exact analytical grad)."""
    rng = np.random.default_rng(seed + 11)
    x_data = rng.standard_normal((n_samples, in_dim)) * 0.5
    labels = rng.integers(0, n_classes, size=n_samples)
    y_oh = np.eye(n_classes, dtype=np.float64)[labels]
    s1 = in_dim * hidden
    dim = s1 + hidden * n_classes
    x0 = rng.standard_normal(dim) * 0.2

    def fg(theta: FloatArray) -> tuple[float, FloatArray]:
        w1 = theta[:s1].reshape(in_dim, hidden)
        w2 = theta[s1:].reshape(hidden, n_classes)
        h = np.tanh(x_data @ w1)
        logits = h @ w2
        probs = _softmax(logits)
        loss = float(-np.mean(np.sum(y_oh * np.log(np.maximum(probs, 1e-12)), axis=-1)))
        d_logits = (probs - y_oh) / n_samples
        g_w2 = h.T @ d_logits
        d_h = (d_logits @ w2.T) * (1.0 - h * h)
        g_w1 = x_data.T @ d_h
        return loss, np.ascontiguousarray(np.concatenate([g_w1.ravel(), g_w2.ravel()]), dtype=np.float64)

    prob = BenchmarkProblem("cifar10_mini", dim, fg, x0, 0.0, None, ((in_dim, hidden), (hidden, n_classes)))
    return AlgoPerfWorkload("cifar10_mini", prob, target_metric=0.5)
