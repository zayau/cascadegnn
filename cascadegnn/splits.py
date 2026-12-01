"""Train/validation/test splits.

* ``random_split`` reproduces the benchmark protocol (shuffled 85/5/10 split of graphs).
  Because every outage set appears under up to 500 loading conditions, the same outage can
  land in both train and test, so this split rewards memorising outages.
* ``grouped_kfold`` holds out whole outage sets (unseen contingencies), stratified by
  severity so that every test fold contains its share of the rare, large blackouts.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def severity_strata(y: np.ndarray, severe_quantile: float = 0.99) -> np.ndarray:
    """0 = no demand lost, 1 = some demand lost, 2 = severe (above the given quantile of y)."""
    severe = np.quantile(y, severe_quantile)
    return np.where(y <= 0, 0, np.where(y > severe, 2, 1))


def random_split(n: int, seed: int = 0, ratios=(0.85, 0.05, 0.10)):
    """Shuffled split of graph indices (benchmark protocol). Returns (train, val, test) arrays."""
    perm = np.random.default_rng(seed).permutation(n)
    a, b = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    return perm[:a], perm[a:b], perm[b:]


def grouped_kfold(groups: np.ndarray, y: np.ndarray, fold: int, n_folds: int = 5,
                  seed: int = 0, val_folds: int = 10):
    """Hold out whole outage sets: fold ``fold`` of a stratified grouped k-fold is the test set.

    A further grouped split of the remaining data (1 / ``val_folds`` of it) is used for
    validation / early stopping, so validation outages are also unseen during training.

    Args:
        groups: [n] outage-set id of every graph.
        y: [n] demand not served (used for severity stratification).
        fold: which of the ``n_folds`` folds is the test set.
    Returns:
        (train, val, test) index arrays.
    """
    strata = severity_strata(y)
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rest, test = list(outer.split(np.zeros(len(y)), strata, groups))[fold]
    inner = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=seed + 1)
    tr, va = next(inner.split(np.zeros(len(rest)), strata[rest], groups[rest]))
    return rest[tr], rest[va], test
