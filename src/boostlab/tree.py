"""A regression tree grown on gradients, as in XGBoost.

For a leaf with G = sum g and H = sum h the best value and its score are

    w = -soft(G, alpha) / (H + lam),      score = soft(G, alpha)^2 / (H + lam),

and a split is worth  gain = (score_left + score_right - score_parent) / 2.

The tree is grown to `max_depth` first. Splits with gain < gamma are then removed
from the bottom up, so a weak split survives if a strong one follows below it.
XGBoost leaves out the factor 1/2, so its `gamma` equals twice the one used here.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    value: float
    n: int
    feature: int = -1
    threshold: float = np.nan
    gain: float = 0.0
    missing_left: bool = True
    left: "Node" = None
    right: "Node" = None


def soft(G, alpha):
    """Soft threshold: the effect of the L1 penalty."""
    return np.sign(G) * np.maximum(np.abs(G) - alpha, 0.0)


class Tree:
    """Depth-wise tree with exact split search; missing values (NaN) pick the better side.

    Where the training data had no missing value, they follow the larger group.
    """

    def __init__(self, max_depth=3, lam=1.0, alpha=0.0, gamma=0.0, min_child_weight=1.0):
        self.max_depth, self.lam, self.alpha = max_depth, lam, alpha
        self.gamma, self.min_child_weight = gamma, min_child_weight

    def _score(self, G, H):
        return soft(G, self.alpha) ** 2 / (H + self.lam)

    def best_split(self, X, g, h):
        """(gain, feature, threshold, missing_left) of the best split, or None."""
        G, H, best = g.sum(), h.sum(), None
        parent = self._score(G, H)
        for j in range(X.shape[1]):
            x = X[:, j]
            known = ~np.isnan(x)
            order = np.argsort(x[known], kind="stable")
            xs = x[known][order]
            cut = np.flatnonzero(xs[1:] > xs[:-1])  # split between different values only
            if len(cut) == 0:
                continue
            GL = np.cumsum(g[known][order])[cut]
            HL = np.cumsum(h[known][order])[cut]
            Gm, Hm = g[~known].sum(), h[~known].sum()
            for missing_left in ((True, False) if (~known).any() else (True,)):
                gl, hl = GL + missing_left * Gm, HL + missing_left * Hm
                gain = 0.5 * (self._score(gl, hl) + self._score(G - gl, H - hl) - parent)
                small = (hl < self.min_child_weight) | (H - hl < self.min_child_weight)
                gain = np.where(small, -np.inf, gain)
                k = int(np.argmax(gain))
                if gain[k] > 1e-12 and (best is None or gain[k] > best[0] + 1e-12):
                    low, high = xs[cut[k]], xs[cut[k] + 1]
                    middle = low / 2 + high / 2
                    if not low < middle <= high:  # -inf, or no number lies between the two
                        middle = high
                    best = (float(gain[k]), j, float(middle), missing_left)
        return best

    def fit(self, X, g, h):
        self.root = self._grow(X, g, h, 0)
        return self

    def _grow(self, X, g, h, depth):
        node = Node(float(-soft(g.sum(), self.alpha) / (h.sum() + self.lam)), len(g))
        split = self.best_split(X, g, h) if depth < self.max_depth else None
        if split is None:
            return node
        node.gain, node.feature, node.threshold, node.missing_left = split
        left = self._goes_left(node, X)
        node.left = self._grow(X[left], g[left], h[left], depth + 1)
        node.right = self._grow(X[~left], g[~left], h[~left], depth + 1)
        if not np.isnan(X[:, node.feature]).any():  # nothing learned: follow the majority
            node.missing_left = node.left.n >= node.right.n
        if node.left.left is None and node.right.left is None and node.gain < self.gamma:
            node.left = node.right = None  # prune
        return node

    @staticmethod
    def _goes_left(node, X):
        x = X[:, node.feature]
        return np.where(np.isnan(x), node.missing_left, x < node.threshold)

    def leaves(self, X):
        """Every leaf with the row numbers that end up in it."""
        stack = [(self.root, np.arange(len(X)))]
        while stack:
            node, i = stack.pop()
            if node.left is None:
                yield node, i
                continue
            left = self._goes_left(node, X[i])
            stack += [(node.left, i[left]), (node.right, i[~left])]

    def set_leaves(self, X, residuals, value):
        """Give every leaf the number value(residuals of its rows)."""
        for node, i in self.leaves(X):
            if len(i):
                node.value = value(residuals[i])

    def predict(self, X):
        out = np.empty(len(X))
        for node, i in self.leaves(X):
            out[i] = node.value
        return out

    def nodes(self):
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            if node.left is not None:
                stack += [node.left, node.right]
