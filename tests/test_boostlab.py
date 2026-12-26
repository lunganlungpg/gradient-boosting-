"""The from-scratch code against theory, and against XGBoost."""

import numpy as np
import pytest

from boostlab import (
    AsymmetricLogistic,
    GradientBoosting,
    Logistic,
    Quantile,
    SquaredError,
    Tree,
    greedy_target_encode,
    ordered_target_encode,
)

xgb = pytest.importorskip("xgboost")


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4)).astype(np.float32).astype(float)
    y = np.sin(2 * X[:, 0]) + X[:, 1] * (X[:, 2] > 0) + 0.2 * rng.standard_normal(400)
    return X, y


@pytest.mark.parametrize("loss", [SquaredError(), Logistic(), AsymmetricLogistic(5)])
def test_derivatives_match_finite_differences(loss):
    y, F, e = np.array([0.0, 1, 1, 0]), np.array([-1.0, 0.3, 2, 0.7]), 1e-4
    w = loss._weight(y) if hasattr(loss, "_weight") else np.ones(4)

    def one(i, f):
        return loss.value(y[i:i + 1], np.array([f])) * w[i]

    g, h = loss.derivatives(y, F)
    for i in range(4):
        up, mid, low = one(i, F[i] + e), one(i, F[i]), one(i, F[i] - e)
        assert g[i] == pytest.approx((up - low) / (2 * e), abs=1e-6)
        assert h[i] == pytest.approx((up - 2 * mid + low) / e**2, abs=1e-5)


def test_leaf_value_minimises_the_penalised_objective():
    rng = np.random.default_rng(1)
    g, h = rng.normal(size=30) + 0.4, rng.uniform(0.1, 1, 30)
    w = Tree(max_depth=0, lam=2, alpha=1.5).fit(np.zeros((30, 1)), g, h).root.value
    grid = np.linspace(-3, 3, 60001)
    objective = g.sum() * grid + 0.5 * (h.sum() + 2) * grid**2 + 1.5 * np.abs(grid)
    assert w == pytest.approx(grid[objective.argmin()], abs=1e-4)


def test_first_step_with_full_rate_is_the_leaf_mean(data):
    X, y = data
    m = GradientBoosting(1, learning_rate=1, max_depth=1, lam=0).fit(X, y)
    root = m.trees_[0].root
    left = X[:, root.feature] < root.threshold
    F = m.predict(X)
    assert np.allclose(F[left], y[left].mean()) and np.allclose(F[~left], y[~left].mean())


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_agrees_with_xgboost(data, task, missing):
    X, y = data
    if missing:
        X = X.copy()
        X[np.random.default_rng(2).random(X.shape) < 0.15] = np.nan
    if task == "classification":
        y = (y > 0.2).astype(float)
    loss = Logistic() if task == "classification" else SquaredError()
    mine = GradientBoosting(25, 0.2, 3, loss, lam=1.5, alpha=0.3, gamma=0.5).fit(X, y)
    ref = xgb.train({"objective": "binary:logistic" if task == "classification"
                     else "reg:squarederror", "eta": 0.2, "max_depth": 3, "lambda": 1.5,
                     "alpha": 0.3, "gamma": 1.0, "tree_method": "exact",
                     "base_score": float(np.mean(y))}, xgb.DMatrix(X, y), 25)
    theirs = ref.predict(xgb.DMatrix(X), output_margin=True)
    assert np.corrcoef(mine.predict(X), theirs)[0, 1] > 0.9999
    assert np.abs(mine.predict(X) - theirs).max() < 1e-3


def test_training_loss_never_rises(data):
    X, y = data
    m = GradientBoosting(60, 0.3, 3).fit(X, y)
    assert (np.diff(m.train_loss_) <= 1e-12).all()


def test_early_stopping_keeps_the_best_round(data):
    X, y = data
    m = GradientBoosting(500, 0.5, 5, early_stopping=10).fit(X[:200], y[:200], (X[200:], y[200:]))
    assert len(m.trees_) == int(np.argmin(m.valid_loss_)) + 1 < 500


def test_early_stopping_keeps_the_best_round_when_all_trees_are_used(data):
    X, y = data
    m = GradientBoosting(12, 0.8, 6, early_stopping=50).fit(X[:60], y[:60], (X[200:], y[200:]))
    best = int(np.argmin(m.valid_loss_)) + 1
    assert best < 12
    assert len(m.trees_) == best


def test_missing_values_not_seen_in_training_follow_the_larger_group():
    x = np.r_[np.zeros(10), np.ones(190)][:, None]
    m = GradientBoosting(50, 0.3, 1).fit(x, 10 * x[:, 0])
    assert m.predict(np.array([[np.nan]]))[0] == pytest.approx(10, abs=0.2)


def test_infinite_and_neighbouring_values_can_be_split():
    x = np.r_[np.full(100, -np.inf), np.linspace(1, 2, 100)][:, None]  # log(0) and others
    y = np.r_[np.full(100, 5.0), np.zeros(100)]
    assert np.allclose(GradientBoosting(100, 0.3, 1).fit(x, y).predict(x), y, atol=0.1)
    for low in (1.0, np.nextafter(1.0, 2)):  # no number lies between the two
        x = np.repeat([low, np.nextafter(low, 2)], 50)[:, None]
        p = GradientBoosting(100, 0.3, 1).fit(x, np.repeat([0.0, 1], 50)).predict(x)
        assert np.allclose(p, np.repeat([0.0, 1], 50), atol=0.02)


def test_wrong_targets_are_refused(data):
    X, _ = data
    y = np.where(X[:, 0] > np.median(X[:, 0]), 1.0, -1.0)
    with pytest.raises(ValueError, match="0 or 1"):
        GradientBoosting(5, loss=Logistic()).fit(X, y)
    y[3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        GradientBoosting(5).fit(X, y)
    assert GradientBoosting(0).fit(X, np.ones(len(X))).predict(X[:7]).shape == (7,)


def test_quantile_loss_covers_the_requested_share():
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (2000, 1))
    y = X[:, 0] + (0.2 + X[:, 0]) * rng.standard_normal(2000)
    m = GradientBoosting(200, 0.1, 2, Quantile(0.9), min_child_weight=50).fit(X, y)
    assert np.mean(y <= m.predict(X)) == pytest.approx(0.9, abs=0.03)


def test_quantile_loss_works_at_any_scale():
    """Yields in kg/ha: the model must follow them as well as the same yields in t/ha."""
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (600, 1))
    y = 4 + 2 * X[:, 0] + 0.3 * rng.standard_normal(600)
    fits = [GradientBoosting(60, 0.1, 2, Quantile(0.9), min_child_weight=30).fit(X, s * y)
            for s in (1, 1000)]
    assert np.allclose(fits[0].predict(X) * 1000, fits[1].predict(X))
    assert np.mean(1000 * y <= fits[1].predict(X)) == pytest.approx(0.9, abs=0.02)
    assert np.corrcoef(X[:, 0], fits[1].predict(X))[0, 1] > 0.95


def test_trees_cannot_extrapolate(data):
    X, y = data
    m = GradientBoosting(30).fit(X, y)
    assert np.allclose(m.predict(np.full((1, 4), 50.0)), m.predict(np.full((1, 4), 500.0)))


def test_ordered_encoding_does_not_leak():
    rng = np.random.default_rng(4)
    cat, y = rng.integers(0, 1000, 5000), rng.integers(0, 2, 5000)  # no relation at all
    assert np.corrcoef(greedy_target_encode(cat, y), y)[0, 1] > 0.3
    assert abs(np.corrcoef(ordered_target_encode(cat, y), y)[0, 1]) < 0.05
    new = greedy_target_encode(cat, y, new=np.array([cat[0], 99999]))
    assert new[1] == pytest.approx(y.mean())


def test_worked_example_of_lesson_one():
    X, y = np.array([[0.0], [50], [100], [150]]), np.array([2.0, 4, 5, 5])
    m = GradientBoosting(3, 0.5, 1, lam=0).fit(X, y)
    assert [t.root.threshold for t in m.trees_] == [25, 75, 25]
    steps = [F.round(2).tolist() for F in m.staged_predict(X)]
    assert steps[1] == [3, 4.33, 4.33, 4.33] and steps[2] == [2.67, 4, 4.67, 4.67]
