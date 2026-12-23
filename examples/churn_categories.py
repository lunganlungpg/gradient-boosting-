"""Customer churn: categorical columns with thousands of levels.

Simulated customers. City has 3 000 levels with very unequal counts and a real effect
on churn. The same model family is fed the city in seven different ways.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from boostlab import greedy_target_encode
from boostlab.losses import sigmoid
from examples.common import SEED, THREADS, save, summarise

CITIES = 3000
CAT = ["city", "device", "tier", "category"]
NUM = ["tenure", "price", "visits"]


class World:
    """Effects of the levels; fixed within one repeat."""

    def __init__(self, rng):
        self.city = rng.normal(0, 0.9, CITIES)
        self.share = rng.dirichlet(np.full(CITIES, 0.35))
        self.pair = rng.normal(0, 0.6, (4, 25))  # tier x product category

    def draw(self, rng, n):
        d = pd.DataFrame({
            "city": rng.choice(CITIES, n, p=self.share), "device": rng.integers(0, 6, n),
            "tier": rng.integers(0, 4, n), "category": rng.integers(0, 25, n),
            "tenure": rng.gamma(2, 12, n), "price": rng.lognormal(3, 0.4, n),
            "visits": rng.poisson(6, n).astype(float)})
        z = (-1.0 + self.city[d.city] + self.pair[d.tier, d.category] + 0.4 * (d.device == 2)
             - 0.03 * d.tenure + 0.02 * (d.price - 20) - 0.1 * (d.visits - 6))
        return d, (rng.random(n) < sigmoid(z)).astype(int).to_numpy()


def booster(cat=False, trees=300):
    return xgb.XGBClassifier(n_estimators=trees, learning_rate=0.06, max_depth=5, reg_lambda=5,
                             min_child_weight=5, subsample=0.8, n_jobs=THREADS, tree_method="hist",
                             enable_categorical=cat, random_state=0)


def as_category(d):
    return d.assign(**{c: pd.Categorical(d[c], categories=range(CITIES if c == "city" else 25))
                       for c in CAT})


def xgb_numbers(Z, y, Zt):
    m = booster().fit(Z, y)
    return m.predict_proba(Z)[:, 1], m.predict_proba(Zt)[:, 1]


def ordinal(d, y, dt):
    return xgb_numbers(d, y, dt)


def one_hot(d, y, dt):
    enc = OneHotEncoder(handle_unknown="ignore").fit(d[CAT])
    from scipy.sparse import csr_matrix, hstack

    def make(a):
        return hstack([enc.transform(a[CAT]), csr_matrix(a[NUM].to_numpy())]).tocsr()
    return xgb_numbers(make(d), y, make(dt))


def encoded_test(d, y, dt):
    return dt.assign(**{c: greedy_target_encode(d[c], y, 10, new=dt[c].to_numpy()) for c in CAT})


def target_leaky(d, y, dt):
    """Encoding computed on the training rows themselves, without smoothing."""
    Z = d.assign(**{c: greedy_target_encode(d[c], y, 0.01) for c in CAT})
    Zt = dt.assign(**{c: greedy_target_encode(d[c], y, 0.01, new=dt[c].to_numpy()) for c in CAT})
    return xgb_numbers(Z, y, Zt)


def target_out_of_fold(d, y, dt):
    Z = d.assign(**{c: 0.0 for c in CAT})
    for a, b in KFold(5, shuffle=True, random_state=0).split(d):
        for c in CAT:
            Z.iloc[b, Z.columns.get_loc(c)] = greedy_target_encode(
                d[c].iloc[a], y[a], 10, new=d[c].iloc[b].to_numpy())
    return xgb_numbers(Z, y, encoded_test(d, y, dt))


def xgb_native(d, y, dt):
    a, b = as_category(d), as_category(dt)
    m = booster(cat=True).fit(a, y)
    return m.predict_proba(a)[:, 1], m.predict_proba(b)[:, 1]


def lgb_native(d, y, dt):
    a, b = as_category(d), as_category(dt)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31, reg_lambda=5,
                           min_child_samples=20, subsample=0.8, subsample_freq=1,
                           n_jobs=THREADS, verbose=-1, random_state=0).fit(a, y)
    return m.predict_proba(a)[:, 1], m.predict_proba(b)[:, 1]


def cat_native(d, y, dt):
    m = CatBoostClassifier(iterations=300, learning_rate=0.06, depth=6, l2_leaf_reg=5,
                           thread_count=THREADS, verbose=False, allow_writing_files=False,
                           random_seed=0).fit(d, y, cat_features=CAT)
    return m.predict_proba(d)[:, 1], m.predict_proba(dt)[:, 1]


METHODS = {
    "XGBoost, city code as a number": ordinal, "XGBoost, one-hot": one_hot,
    "XGBoost, target encoding on the same rows": target_leaky,
    "XGBoost, target encoding out of fold": target_out_of_fold,
    "XGBoost, native categories": xgb_native, "LightGBM, native categories": lgb_native,
    "CatBoost, native categories": cat_native,
}


def main(repeats=5, n=30000):
    rows = []
    for r in range(repeats):
        rng = np.random.default_rng([SEED, r])
        world = World(rng)
        (d, y), (dt, yt) = world.draw(rng, n), world.draw(rng, n)
        for name, f in METHODS.items():
            start = time.perf_counter()
            train, test = f(d, y, dt)
            rows.append({"method": name, "repeat": r, "auc_train": roc_auc_score(y, train),
                         "auc_test": roc_auc_score(yt, test), "log_loss_test": log_loss(yt, test),
                         "seconds": time.perf_counter() - start})
    save("churn_encoding", summarise(rows, ["method"]))


if __name__ == "__main__":
    main()
