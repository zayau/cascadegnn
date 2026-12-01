"""Evaluation metrics for demand-not-served (DNS) regression.

``r2_batch_mean`` reproduces the PowerGraph benchmark's metric (R^2 computed per test batch of
128 graphs, then averaged), which is biased low for a zero-inflated target; ``r2`` is the
standard R^2 over the whole test set. Severity metrics treat the task as an early-warning
system: was any demand lost, and were the rare large blackouts flagged?
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, mean_absolute_error,
                             precision_score, r2_score, recall_score)


def regression_report(y: np.ndarray, p: np.ndarray, pos_threshold: float, severe_threshold: float,
                      batch_size: int = 128) -> dict:
    """Compute all reported metrics.

    Args:
        y, p: true and predicted DNS for the test graphs (in loader order).
        pos_threshold: prediction above which a graph is flagged as "demand lost"
            (half of the smallest positive DNS seen in training).
        severe_threshold: DNS above which an event counts as severe (99th percentile of training DNS).
        batch_size: batch size for the benchmark's per-batch R^2.
    """
    pos, severe = y > 0, y > severe_threshold
    batches = [r2_score(y[i:i + batch_size], p[i:i + batch_size]) for i in range(0, len(y), batch_size)]
    out = {
        "r2": r2_score(y, p),
        "r2_batch_mean": float(np.mean(batches)),
        "mae": mean_absolute_error(y, p),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "r2_positive": r2_score(y[pos], p[pos]) if pos.sum() > 1 else float("nan"),
        "bal_acc_lost": balanced_accuracy_score(pos, p > pos_threshold),
        "n_severe": int(severe.sum()),
    }
    if severe.any():
        flag = p > severe_threshold
        out.update({
            "severe_recall": recall_score(severe, flag, zero_division=0),
            "severe_precision": precision_score(severe, flag, zero_division=0),
            "severe_ap": average_precision_score(severe, p),
        })
    else:  # a fold without severe events: only false alarms can be measured
        out.update({"severe_recall": float("nan"), "severe_precision": float("nan"), "severe_ap": float("nan"),
                    "severe_false_alarms": int((p > severe_threshold).sum())})
    return {k: float(v) for k, v in out.items()}
