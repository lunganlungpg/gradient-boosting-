"""Turning a categorical column into numbers with the target."""

import numpy as np


def greedy_target_encode(cat, y, prior_weight=1.0, new=None):
    """Mean of y per category, computed on the same rows. Leaks the target.

    With `new`, encodes new rows from the statistics of (cat, y); this is the
    right way to encode test data.
    """
    cat, y = np.asarray(cat), np.asarray(y, dtype=float)
    levels, code = np.unique(cat, return_inverse=True)
    total, n, prior = np.bincount(code, y), np.bincount(code), y.mean()
    table = (total + prior_weight * prior) / (n + prior_weight)
    if new is None:
        return table[code]
    pos = np.clip(np.searchsorted(levels, new), 0, len(levels) - 1)
    return np.where(levels[pos] == new, table[pos], prior)


def ordered_target_encode(cat, y, prior_weight=1.0, seed=0):
    """CatBoost's idea: each row sees only rows that come earlier in a random order."""
    cat, y = np.asarray(cat), np.asarray(y, dtype=float)
    order = np.random.default_rng(seed).permutation(len(y))
    _, code = np.unique(cat, return_inverse=True)
    prior, out = y.mean(), np.empty(len(y))
    total, n = np.zeros(code.max() + 1), np.zeros(code.max() + 1)
    for i in order:
        c = code[i]
        out[i] = (total[c] + prior_weight * prior) / (n[c] + prior_weight)
        total[c] += y[i]
        n[c] += 1
    return out
