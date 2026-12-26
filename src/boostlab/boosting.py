"""The boosting loop."""

import numpy as np

from .losses import SquaredError
from .tree import Tree


class GradientBoosting:
    """F_m(x) = F_{m-1}(x) + learning_rate * tree_m(x).

    Each tree is grown on the gradient and second derivative of the loss at the
    current predictions. `newton=False` ignores the second derivative, which gives
    the classical algorithm of Friedman (2001) up to the leaf values.
    """

    def __init__(self, n_trees=100, learning_rate=0.1, max_depth=3, loss=None, lam=1.0, alpha=0.0,
                 gamma=0.0, min_child_weight=1.0, subsample=1.0, early_stopping=None, newton=True,
                 seed=0):
        self.n_trees, self.learning_rate, self.max_depth = n_trees, learning_rate, max_depth
        self.loss = loss or SquaredError()
        self.tree_args = dict(max_depth=max_depth, lam=lam, alpha=alpha, gamma=gamma,
                              min_child_weight=min_child_weight)
        self.subsample, self.early_stopping = subsample, early_stopping
        self.newton, self.seed = newton, seed

    def fit(self, X, y, valid=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self._check(y)
        rng = np.random.default_rng(self.seed)
        self.start_ = self.loss.start(y)
        self.trees_, self.train_loss_, self.valid_loss_ = [], [], []
        F = np.full(len(y), self.start_)
        if valid is not None:
            Xv, yv = np.asarray(valid[0], dtype=float), np.asarray(valid[1], dtype=float)
            self._check(yv)
            Fv = np.full(len(yv), self.start_)
        for m in range(self.n_trees):
            g, h = self.loss.derivatives(y, F)
            if not self.newton:
                h = np.ones_like(h)
            rows = slice(None)
            if self.subsample < 1:
                rows = rng.choice(len(y), int(self.subsample * len(y)), replace=False)
            tree = Tree(**self.tree_args).fit(X[rows], g[rows], h[rows])
            if hasattr(self.loss, "leaf_value"):
                tree.set_leaves(X[rows], (y - F)[rows], self.loss.leaf_value)
            self.trees_.append(tree)
            F += self.learning_rate * tree.predict(X)
            self.train_loss_.append(self.loss.value(y, F))
            if valid is not None:
                Fv += self.learning_rate * tree.predict(Xv)
                self.valid_loss_.append(self.loss.value(yv, Fv))
                best = int(np.argmin(self.valid_loss_))
                if self.early_stopping and m - best >= self.early_stopping:
                    break
        if self.early_stopping and valid is not None and self.trees_:
            self.trees_ = self.trees_[: int(np.argmin(self.valid_loss_)) + 1]
        return self

    def _check(self, y):
        if not np.isfinite(y).all():
            raise ValueError("y has missing or infinite values; leave these rows out")
        if hasattr(self.loss, "check"):
            self.loss.check(y)

    def staged_predict(self, X):
        """Scores after 0, 1, 2, ... trees."""
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.start_)
        yield F.copy()
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
            yield F.copy()

    def predict(self, X):
        """Score F(x). For the logistic losses apply `losses.sigmoid`."""
        X = np.asarray(X, dtype=float)
        steps = sum((t.predict(X) for t in self.trees_), np.zeros(len(X)))
        return self.start_ + self.learning_rate * steps

    def importance(self, n_features):
        """Total gain per feature, scaled to sum to one."""
        out = np.zeros(n_features)
        for tree in self.trees_:
            for node in tree.nodes():
                if node.left is not None:
                    out[node.feature] += node.gain
        return out / max(out.sum(), 1e-300)
