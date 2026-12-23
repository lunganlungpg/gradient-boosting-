"""Gradient boosting from scratch, written to be read."""

from .boosting import GradientBoosting
from .encoding import greedy_target_encode, ordered_target_encode
from .losses import AsymmetricLogistic, Logistic, Quantile, SquaredError
from .tree import Tree

__version__ = "0.1.0"
__all__ = ["GradientBoosting", "Tree", "SquaredError", "Logistic", "AsymmetricLogistic",
           "Quantile", "ordered_target_encode", "greedy_target_encode"]
