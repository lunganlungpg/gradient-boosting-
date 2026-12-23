"""Click prediction and ranking: training time against accuracy, and learning to rank.

Part 1 times 100 trees on tables of growing size. Part 2 compares a click model with a
ranking objective on simulated search queries. Times depend on the computer; compare
the methods, not the seconds.
"""

import time

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import ndcg_score, roc_auc_score

from boostlab.losses import sigmoid
from examples.common import SEED, THREADS, save, summarise


def simulate_clicks(rng, n, p=20):
    X = rng.standard_normal((n, p)).astype(np.float32)
    z = (-2.3 + 0.8 * X[:, 0] * X[:, 1] + 0.7 * np.sin(2 * X[:, 2])
         + 0.6 * (X[:, 3] > 0.5) * X[:, 4]
         + 0.4 * X[:, 5] - 0.3 * X[:, 6] ** 2 + 0.3 * np.abs(X[:, 7]))
    return X, (rng.random(n) < sigmoid(z)).astype(np.int32)


XGB = {"objective": "binary:logistic", "eta": 0.1, "nthread": THREADS, "lambda": 1}
LGB = {"objective": "binary", "learning_rate": 0.1, "num_threads": THREADS, "verbose": -1,
       "min_data_in_leaf": 20, "lambda_l2": 1}


def xgb_fit(**kw):
    def fit(X, y):
        m = xgb.train({**XGB, **kw}, xgb.DMatrix(X, y), 100)
        return lambda Z: m.predict(xgb.DMatrix(Z))
    return fit


def lgb_fit(**kw):
    def fit(X, y):
        m = lgb.train({**LGB, **kw}, lgb.Dataset(X, y), 100)
        return m.predict
    return fit


def cat_fit(X, y):
    m = CatBoostClassifier(iterations=100, learning_rate=0.1, depth=6, thread_count=THREADS,
                           verbose=False, allow_writing_files=False, random_seed=0).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


# 63 leaves or depth 6 everywhere, so that the trees have about the same size
METHODS = {
    "XGBoost, exact splits": xgb_fit(tree_method="exact", max_depth=6),
    "XGBoost, histogram": xgb_fit(tree_method="hist", max_depth=6),
    "LightGBM, leaf-wise": lgb_fit(num_leaves=63),
    "LightGBM, leaf-wise + GOSS": lgb_fit(num_leaves=63, data_sample_strategy="goss"),
    "CatBoost, symmetric trees": cat_fit,
}


def timing(sizes=(10_000, 100_000, 1_000_000), repeats=3):
    rows = []
    for n in sizes:
        rng = np.random.default_rng([SEED, n])
        X, y = simulate_clicks(rng, n)
        Xt, yt = simulate_clicks(rng, 200_000)
        for name, fit in METHODS.items():
            for r in range(repeats if n < 1_000_000 or "exact" not in name else 1):
                start = time.perf_counter()
                predict = fit(X, y)
                seconds = time.perf_counter() - start
                rows.append({"method": name, "rows": n, "repeat": r, "seconds": seconds,
                             "auc": roc_auc_score(yt, predict(Xt))})
    save("click_timing", summarise(rows, ["method", "rows"]))


def simulate_queries(rng, queries, docs=20):
    """Relevance 0-4 depends on the query; the click model does not know that part."""
    q = np.repeat(np.arange(queries), docs)
    n = len(q)
    X = rng.standard_normal((n, 10)).astype(np.float32)
    popularity = rng.normal(0, 1.5, queries)[q]  # some queries get more relevant results overall
    X[:, 9] = popularity + 0.3 * rng.standard_normal(n)
    s = X[:, 0] + 0.8 * X[:, 1] * (X[:, 2] > 0) + 0.5 * np.sin(2 * X[:, 3])
    s = s + 0.8 * rng.standard_normal(n)
    grade = np.digitize(s + popularity, [0.5, 1.5, 2.5, 3.5])
    return X, grade, np.full(queries, docs)


def ranking(repeats=5):
    rows = []
    for r in range(repeats):
        rng = np.random.default_rng([SEED, 7, r])
        X, y, group = simulate_queries(rng, 1500)
        Xt, yt, _ = simulate_queries(rng, 1500)
        common = {**LGB, "num_leaves": 15, "learning_rate": 0.05, "min_data_in_leaf": 50}
        models = {
            "Regression on the grade": {"objective": "regression"},
            "Click model (grade >= 3)": {"objective": "binary"},
            "LambdaRank": {"objective": "lambdarank", "lambdarank_truncation_level": 15},
        }
        for name, obj in models.items():
            target = (y >= 3).astype(int) if obj["objective"] == "binary" else y
            data = lgb.Dataset(X, target, group=group if name == "LambdaRank" else None)
            score = lgb.train({**common, **obj}, data, 200).predict(Xt).reshape(1500, -1)
            rel = yt.reshape(1500, -1)
            use = rel.max(1) > 0
            rows.append({"method": name, "repeat": r,
                         "ndcg_at_5": ndcg_score(2.0 ** rel[use] - 1, score[use], k=5)})
        shuffled = rng.random((1500, 20))
        rows.append({"method": "Random order", "repeat": r,
                     "ndcg_at_5": ndcg_score(2.0 ** rel[use] - 1, shuffled[use], k=5)})
    save("click_ranking", summarise(rows, ["method"]))


if __name__ == "__main__":
    ranking()
    timing()
