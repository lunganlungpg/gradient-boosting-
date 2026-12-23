"""Credit default: missing values, regularization and unequal costs.

Simulated loan applicants. Income is often missing, and more often for people who
later default, so the gap itself carries information. Missing a default costs ten
times as much as refusing a good customer.
"""

import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from boostlab.losses import AsymmetricLogistic, sigmoid
from examples.common import SEED, THREADS, save, summarise

COST = 10.0
FEATURES = ["income", "debt_ratio", "utilisation", "history_years", "late_payments", "transactions",
            "night_share", "age"]


def simulate(rng, n):
    income = rng.lognormal(10.3, 0.5, n)
    debt = rng.beta(2, 4, n)
    util = rng.beta(2, 3, n)
    history = rng.gamma(2.5, 4, n)
    late = rng.poisson(0.5, n).astype(float)
    trans = rng.gamma(3, 10, n)
    night = rng.beta(1.5, 8, n)
    age = rng.uniform(20, 70, n)
    hidden = rng.random(n) < 0.35  # informal employment, never observed
    z = (-4.3 - 0.7 * (np.log(income) - 10.3) + 2.2 * np.maximum(debt - 0.35, 0) * 3
         + 2.0 * (util > 0.75) + 0.55 * late - 0.05 * history
         + 2.6 * ((trans > 45) & (night > 0.25)) + 0.9 * hidden)
    y = (rng.random(n) < sigmoid(z)).astype(int)
    income[rng.random(n) < np.where(hidden, 0.55, 0.08)] = np.nan
    history[rng.random(n) < 0.15] = np.nan
    return np.column_stack([income, debt, util, history, late, trans, night, age]), y


def boost(X, y, Xv, yv, objective="binary:logistic", obj=None, cost=1.0, **params):
    """Train with early stopping. `cost` weights positives in training and validation alike:
    stopping a weighted model on an unweighted score would stop it too early."""
    p = {"eta": 0.05, "max_depth": 4, "lambda": 5, "min_child_weight": 5, "subsample": 0.8,
         "nthread": THREADS, "seed": 0, "tree_method": "hist", **params}
    if obj is None:
        p |= {"objective": objective, "eval_metric": "logloss"}
        fit = dict(num_boost_round=2000, early_stopping_rounds=50)
    else:
        fit = dict(num_boost_round=300, obj=obj)
        p |= {"base_score": 0.0, "disable_default_eval_metric": 1}
    if "rounds" in p:
        fit = dict(num_boost_round=p.pop("rounds"))
    model = xgb.train(p, xgb.DMatrix(X, y, weight=np.where(y == 1, cost, 1.0)),
                      evals=[(xgb.DMatrix(Xv, yv, weight=np.where(yv == 1, cost, 1.0)), "valid")],
                      verbose_eval=False, **fit)
    best = getattr(model, "best_iteration", None)
    span = (0, best + 1) if "early_stopping_rounds" in fit else (0, 0)
    return lambda Z: model.predict(xgb.DMatrix(Z), iteration_range=span,
                                   output_margin=obj is not None)


def cost_per_1000(y, refuse):
    return 1000 * (COST * ((y == 1) & ~refuse).sum() + ((y == 0) & refuse).sum()) / len(y)


def main(repeats=5, n=30000):
    models, costs, keep = [], [], {}
    for r in range(repeats):
        rng = np.random.default_rng([SEED, r])
        (X, y), (Xv, yv), (Xt, yt) = (simulate(rng, m) for m in (n, n // 3, n))
        fill = SimpleImputer(strategy="median").fit(X)
        imp = [fill.transform(a) for a in (X, Xv, Xt)]
        logit = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
        plain = boost(X, y, Xv, yv)
        prob = {
            "Logistic regression": logit.predict_proba(Xt)[:, 1],
            "XGBoost, median imputation": boost(imp[0], y, imp[1], yv)(imp[2]),
            "XGBoost, overgrown (depth 10, 1000 trees, no penalty)": boost(
                X, y, Xv, yv, rounds=1000, eta=0.1, max_depth=10, subsample=1.0, min_child_weight=1,
                **{"lambda": 0})(Xt),
            "XGBoost, missing values native": plain(Xt),
        }
        for name, p in prob.items():
            models.append({"model": name, "repeat": r, "auc": roc_auc_score(yt, p),
                           "average_precision": average_precision_score(yt, p),
                           "log_loss": log_loss(yt, np.clip(p, 1e-7, 1 - 1e-7))})

        p, cut = plain(Xt), 1 / (1 + COST)
        loss = AsymmetricLogistic(COST)
        custom = boost(X, y, Xv, yv, obj=lambda f, d: loss.derivatives(d.get_label(), f))
        weighted = boost(X, y, Xv, yv, cost=COST)
        iso = IsotonicRegression(out_of_bounds="clip").fit(weighted(Xv), yv)
        rules = {
            "Log loss, refuse if p > 0.5": p > 0.5,
            f"Log loss, refuse if p > 1/{1 + COST:.0f}": p > cut,
            "Weighted log loss (defaults x 10), p > 0.5": weighted(Xt) > 0.5,
            "Custom asymmetric loss, p > 0.5": sigmoid(custom(Xt)) > 0.5,
            "Weighted loss recalibrated, p > 1/11": iso.predict(weighted(Xt)) > cut,
            "Refuse nobody": np.zeros(len(yt), bool),
        }
        for name, refuse in rules.items():
            costs.append({"rule": name, "repeat": r, "cost_per_1000": cost_per_1000(yt, refuse),
                          "defaults_caught": refuse[yt == 1].mean(),
                          "good_refused": refuse[yt == 0].mean()})
        if r == 0:
            q = np.linspace(0.005, 0.6, 120)
            pw = weighted(Xt)
            keep = {"cut": q, "cost": np.array([cost_per_1000(yt, p > c) for c in q]),
                    "p": p, "p_weighted": pw, "y": yt,
                    "missing_rate_default": np.isnan(Xt[yt == 1, 0]).mean(),
                    "missing_rate_good": np.isnan(Xt[yt == 0, 0]).mean()}
            print(f"default rate {yt.mean():.3f}; income missing "
                  f"{keep['missing_rate_default']:.2f} (default), "
                  f"{keep['missing_rate_good']:.2f} (good)")
    save("credit_models", summarise(models, ["model"]))
    save("credit_costs", summarise(costs, ["rule"]), **keep)


if __name__ == "__main__":
    main()
