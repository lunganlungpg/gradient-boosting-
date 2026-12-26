"""Loss functions. Each gives a starting score, the gradient g and the second derivative h.

A loss may also have `leaf_value(residuals)`. The leaves then take this value instead of
the Newton step -G / (H + lam).
"""

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class SquaredError:
    """L = (y - F)^2 / 2, so -g is the ordinary residual."""

    def start(self, y):
        return float(np.mean(y))

    def value(self, y, F):
        return float(np.mean((y - F) ** 2) / 2)

    def derivatives(self, y, F):
        return F - y, np.ones_like(F)


class Logistic:
    """Log loss for y in {0, 1}; F is the log-odds."""

    def check(self, y):
        if not np.isin(y, (0, 1)).all():
            raise ValueError("the logistic loss needs y = 0 or 1; recode the classes first")

    def start(self, y):
        p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def value(self, y, F):
        return float(np.mean(np.logaddexp(0, F) - y * F))

    def derivatives(self, y, F):
        p = sigmoid(F)
        return p - y, p * (1 - p)


class AsymmetricLogistic(Logistic):
    """Log loss in which every positive case (a missed fraud) counts `cost` times."""

    def __init__(self, cost=10.0):
        self.cost = cost

    def _weight(self, y):
        return np.where(y == 1, self.cost, 1.0)

    def start(self, y):
        return super().start(np.average(y, weights=self._weight(y)))

    def value(self, y, F):
        return float(np.average(np.logaddexp(0, F) - y * F, weights=self._weight(y)))

    def derivatives(self, y, F):
        g, h = super().derivatives(y, F)
        w = self._weight(y)
        return w * g, w * h


class Quantile:
    """Pinball loss for the quantile `q`.

    Its second derivative is zero, so h = 1 is used to find the splits. The gradient
    is -q or 1 - q whatever the size of the error, so it cannot say how far to step:
    a leaf takes the q-quantile of its residuals instead.
    """

    def __init__(self, q=0.9):
        self.q = q

    def start(self, y):
        return float(np.quantile(y, self.q))

    def value(self, y, F):
        d = y - F
        return float(np.mean(np.maximum(self.q * d, (self.q - 1) * d)))

    def derivatives(self, y, F):
        return np.where(y > F, -self.q, 1 - self.q), np.ones_like(F)

    def leaf_value(self, residuals):
        return float(np.quantile(residuals, self.q))
