"""Crop yield from soil, rain and fertilizer: plateaus, interactions and honest validation.

Simulated plots in many fields. Yield rises with nitrogen to a plateau, and both the
slope and the plateau depend on soil moisture. Every field also has its own level that
no covariate explains, which makes random cross-validation too optimistic.
"""

import numpy as np
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from examples.common import SEED, THREADS, save, summarise

FEATURES = ["N", "EC", "elevation", "rain", "moisture"]


def response(N, EC, elevation, rain, moisture):
    """Expected yield (t/ha) without the field effect: a quadratic-plateau in N."""
    top = 60 + 130 * moisture  # N rate at which the plateau starts
    u = np.minimum(N / top, 1)
    return (2.2 + (1.0 + 3.2 * moisture) * (2 * u - u**2) + 0.7 * np.exp(-((EC - 0.9) / 0.35) ** 2)
            - 0.25 * elevation + 0.6 * np.tanh((rain - 550) / 120))


def simulate(rng, fields=60, plots=40, field_sd=0.45, noise_sd=0.35):
    f = np.repeat(np.arange(fields), plots)
    rain = rng.normal(560, 120, fields)[f]
    base, ec0 = rng.uniform(0.15, 0.85, fields)[f], rng.uniform(0.3, 1.6, fields)[f]
    n = len(f)
    moisture = np.clip(base + 0.12 * rng.standard_normal(n), 0, 1)
    EC = np.clip(ec0 + 0.15 * rng.standard_normal(n), 0.05, None)
    elevation = rng.standard_normal(n)
    N = rng.choice([0, 30, 60, 90, 120, 150, 180, 210], n).astype(float)
    X = np.column_stack([N, EC, elevation, rain, moisture])
    truth = response(*X.T)
    y = truth + field_sd * rng.standard_normal(fields)[f] + noise_sd * rng.standard_normal(n)
    return X, y, truth, f


def booster(**kw):
    return xgb.XGBRegressor(**{"n_estimators": 400, "learning_rate": 0.04, "max_depth": 3,
                               "min_child_weight": 10, "subsample": 0.7, "reg_lambda": 5,
                               "n_jobs": THREADS, "random_state": 0, **kw})


MODELS = {
    "Linear regression": LinearRegression,
    "Quadratic with all interactions": lambda: make_pipeline(
        PolynomialFeatures(2, include_bias=False), StandardScaler(),
        RidgeCV(np.logspace(-3, 3, 13))),
    "Random forest": lambda: RandomForestRegressor(300, min_samples_leaf=5, max_features=0.6,
                                                   n_jobs=THREADS, random_state=0),
    "GBM (scikit-learn)": lambda: GradientBoostingRegressor(
        n_estimators=400, learning_rate=0.04, max_depth=3, min_samples_leaf=10, subsample=0.7,
        random_state=0),
    "XGBoost": booster,
}


class TunedByField:
    """XGBoost whose size and penalties are chosen by cross-validation over whole fields."""

    GRID = {"max_depth": [2, 3], "n_estimators": [100, 200, 400], "min_child_weight": [10, 60],
            "colsample_bynode": [0.4, 1.0]}

    def fit(self, X, y, groups):
        cv = GroupKFold(5)
        self.search = GridSearchCV(booster(n_jobs=1), self.GRID, cv=cv, n_jobs=THREADS,
                                   scoring="neg_mean_squared_error").fit(X, y, groups=groups)
        return self

    def predict(self, X):
        return self.search.predict(X)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main(repeats=5):
    rows, keep = [], {}
    for r in range(repeats):
        rng = np.random.default_rng([SEED, r])
        X, y, truth, field = simulate(rng)
        Xn, yn, tn, _ = simulate(rng, fields=200)  # new fields
        for name, make in {**MODELS, "XGBoost, tuned by field": None}.items():
            if make is None:
                m = TunedByField().fit(X, y, field)
                best = booster(**m.search.best_params_)
            else:
                m, best = make().fit(X, y), make()
            random = cross_val_predict(best, X, y, cv=KFold(5, shuffle=True, random_state=0))
            grouped = cross_val_predict(best, X, y, cv=GroupKFold(5), groups=field)
            p = m.predict(Xn)
            rows.append({"model": name, "repeat": r, "random_cv": rmse(y, random),
                         "cv_by_field": rmse(y, grouped), "new_fields": rmse(yn, p),
                         "new_fields_truth": rmse(tn, p)})
            if r == 0:
                N = np.arange(0, 301, 5.0)
                for level, w in (("dry", 0.25), ("wet", 0.75)):
                    G = np.column_stack([N, np.full_like(N, 0.9), 0 * N, 0 * N + 560, 0 * N + w])
                    keep[f"{name}|{level}"] = m.predict(G)
                    keep[f"truth|{level}"] = response(*G.T)
                keep["N"] = N
                if name == "XGBoost":
                    contrib = m.get_booster().predict(xgb.DMatrix(Xn), pred_contribs=True)
                    keep["shap"], keep["shap_X"] = contrib[:3000, :-1], Xn[:3000]
    save("yield_models", summarise(rows, ["model"]), **keep)


if __name__ == "__main__":
    main()
