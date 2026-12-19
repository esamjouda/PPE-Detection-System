"""Threshold selection and interval estimation for the Stage 2 classifiers.

Split out from the training loop because the gate and the items are thresholded on
different objectives, and that asymmetry is a decision worth being able to read on
its own.
"""
from __future__ import annotations

import numpy as np


def prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray,
                      grid: int = 512) -> tuple[float, float]:
    """Threshold maximising F1. Used for the ITEM dimensions only."""
    if len(y_true) == 0 or y_true.max() == y_true.min():
        return 0.5, 0.0
    ths = np.unique(np.quantile(score, np.linspace(0.0, 1.0, grid)))
    best_t, best_f = 0.5, -1.0
    for t in ths:
        _, _, f = prf(y_true, (score >= t).astype(int))
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t, best_f


def recall_constrained_threshold(y_true: np.ndarray, score: np.ndarray,
                                 min_recall: float = 0.98,
                                 grid: int = 2048) -> dict:
    """Highest threshold that still meets a recall floor. Used for the GATES.

    Gate costs are asymmetric: rejecting a real region loses the worker from the
    verdict entirely, while accepting a non-region produces a phantom verdict that
    temporal voting can absorb. Tuning a gate by F1 trades recall for precision at
    an exchange rate that does not reflect that, so the gate is pinned at recall
    and precision is whatever falls out -- and reported, not hidden.
    """
    out = {"min_recall": min_recall}
    if len(y_true) == 0 or y_true.max() == y_true.min():
        out.update(threshold=0.5, recall=float("nan"), precision=float("nan"),
                   false_accept_rate=float("nan"), achievable=False)
        return out
    ths = np.unique(np.quantile(score, np.linspace(0.0, 1.0, grid)))
    chosen, best = float(ths[0]), None
    for t in ths:
        pred = (score >= t).astype(int)
        p, r, f = prf(y_true, pred)
        if r >= min_recall:
            chosen, best = float(t), (p, r, f)
    if best is None:                       # floor unreachable: take the best recall
        t = float(ths[0])
        p, r, f = prf(y_true, (score >= t).astype(int))
        chosen, best = t, (p, r, f)
        out["achievable"] = False
    else:
        out["achievable"] = True
    pred = (score >= chosen).astype(int)
    neg = y_true == 0
    out.update(
        threshold=chosen, precision=best[0], recall=best[1], f1=best[2],
        false_accept_rate=float(np.mean(pred[neg])) if neg.any() else float("nan"),
        n_pos=int((y_true == 1).sum()), n_neg=int(neg.sum()),
    )
    return out


def bootstrap_f1_ci(y_true: np.ndarray, y_pred: np.ndarray, n: int = 2000,
                    alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI on F1, resampling crops.

    Reported alongside every point estimate that a gate is adjudicated on. With
    ~500 eye_protection positives the interval is wide enough to straddle the 0.85
    threshold, and that has to be visible rather than resolved by rounding.
    """
    if len(y_true) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    fs = np.empty(n)
    for i in range(n):
        k = idx[i]
        fs[i] = prf(y_true[k], y_pred[k])[2]
    return float(np.quantile(fs, alpha / 2)), float(np.quantile(fs, 1 - alpha / 2))
