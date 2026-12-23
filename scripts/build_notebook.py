"""Write and run notebooks/gradient_boosting_tutorial.ipynb (needs nbformat, nbclient, ipykernel)."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

CELLS = [
    ("md", """# Gradient boosting: a hands-on tutorial

We build a boosting model in about 30 lines, compare it with XGBoost, and then use the library
as you would in a project. The theory is in the [lessons](https://github.com/lunganlungpg/gradient-boosting-#lessons).

On Google Colab, everything needed is installed already. Otherwise run
`pip install numpy matplotlib scikit-learn xgboost`."""),
    ("code", """import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(13173)
x = np.sort(rng.uniform(0, 10, 150))
truth = lambda x: np.sin(1.3 * x) + 0.6 * (x > 6.5)
y = truth(x) + 0.3 * rng.standard_normal(150)
grid = np.linspace(0, 10, 500)

plt.figure(figsize=(8, 3))
plt.plot(x, y, "o", ms=3, color="k", label="simulated data")
plt.plot(grid, truth(grid), "--", color="grey", label="true curve")
plt.legend();"""),
    ("md", """## 1. A tree with one split

The tree tries every threshold and keeps the one that leaves the smallest squared error."""),
    ("code", """def fit_stump(x, r):
    best = None
    for t in (x[1:] + x[:-1]) / 2:                 # x is sorted
        left, right = r[x < t], r[x >= t]
        sse = ((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = sse, t, left.mean(), right.mean()
    return best[1:]


def predict_stump(stump, x):
    t, left, right = stump
    return np.where(x < t, left, right)


print("threshold, left value, right value:", np.round(fit_stump(x, y), 2))"""),
    ("md", """## 2. Boosting

Start with the mean. Then repeat: fit a stump to the residuals and add a fraction of it."""),
    ("code", """def boost(x, y, n_trees, rate):
    F, stumps = np.full(len(y), y.mean()), []
    for _ in range(n_trees):
        stump = fit_stump(x, y - F)
        F += rate * predict_stump(stump, x)
        stumps.append(stump)
    return y.mean(), stumps


def predict(model, x, rate):
    start, stumps = model
    return start + rate * sum(predict_stump(s, x) for s in stumps)


fig, axes = plt.subplots(1, 3, figsize=(13, 3), sharey=True)
for ax, m in zip(axes, (3, 30, 300)):
    model = boost(x, y, m, 0.2)
    ax.plot(x, y, "o", ms=2.5, color="k")
    ax.plot(grid, truth(grid), "--", color="grey")
    ax.plot(grid, predict(model, grid, 0.2), color="#257de0", lw=2)
    ax.set_title(f"{m} trees")"""),
    ("md", """**Exercise.** Change the learning rate to 1.0. How many trees are now enough, and what happens with 300?

## 3. The same with XGBoost

With stumps, no penalty and exact splits, XGBoost gives the same predictions."""),
    ("code", """ours = predict(boost(x, y, 50, 0.2), x, 0.2)
library = xgb.XGBRegressor(n_estimators=50, learning_rate=0.2, max_depth=1, reg_lambda=0,
                           min_child_weight=0, tree_method="exact", base_score=y.mean())
library.fit(x[:, None], y)
print("largest difference:", np.abs(ours - library.predict(x[:, None])).max())"""),
    ("md", """## 4. A small project: yield and fertilizer

Yield depends on nitrogen up to a plateau, and the plateau is higher in moist soil. We use three
sets: one to train, one to choose the number of trees, one for the final error."""),
    ("code", """n = 3000
N, moisture, clay = rng.uniform(0, 200, n), rng.uniform(0, 1, n), rng.uniform(5, 45, n)
u = np.minimum(N / (60 + 100 * moisture), 1)
expected = 2 + (1 + 3 * moisture) * (2 * u - u**2) - 0.002 * (clay - 25) ** 2
yields = expected + 0.4 * rng.standard_normal(n)
X = np.column_stack([N, moisture, clay])

X_train, X_rest, y_train, y_rest = train_test_split(X, yields, test_size=0.4, random_state=0)
X_valid, X_test, y_valid, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0)

model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, min_child_weight=5,
                         subsample=0.8, reg_lambda=5, early_stopping_rounds=50, random_state=0)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
A = lambda X: np.column_stack([np.ones(len(X)), X])
linear = A(X_test) @ np.linalg.lstsq(A(X_train), y_train, rcond=None)[0]
print("trees chosen by early stopping:", model.best_iteration + 1)
print(f"test RMSE  linear {rmse(linear, y_test):.3f}   XGBoost {rmse(model.predict(X_test), y_test):.3f}"
      "   noise 0.400")"""),
    ("md", """## 5. What did the model learn?"""),
    ("code", """rates = np.linspace(0, 260, 200)
plt.figure(figsize=(8, 3.3))
for w, colour in ((0.15, "#f47230"), (0.85, "#257de0")):
    Z = np.column_stack([rates, np.full(200, w), np.full(200, 25.0)])
    top = np.minimum(rates / (60 + 100 * w), 1)
    plt.plot(rates, model.predict(Z), color=colour, label=f"moisture {w}")
    plt.plot(rates, 2 + (1 + 3 * w) * (2 * top - top**2), "--", color=colour, lw=1)
plt.axvspan(200, 260, color="0.94")
plt.text(230, 2.2, "no data", ha="center")
plt.xlabel("nitrogen (kg/ha)"); plt.ylabel("yield (t/ha)"); plt.legend();"""),
    ("md", """Dashed: the truth. The model found the plateau and the interaction without being told. Beyond
200 kg/ha it only repeats its last value, because trees cannot extrapolate.

**Exercises**

1. Remove `early_stopping_rounds` and set `max_depth=10`. Compare training and test error.
2. Use only 150 rows. Is XGBoost still better than the linear model?
3. Add `monotone_constraints=(1, 0, 0)`. What changes in the curves?

**Next:** [four worked examples](https://github.com/lunganlungpg/gradient-boosting-/blob/main/docs/lessons/06_worked_examples.md)
on credit default, crop yield, click ranking and customer churn."""),
]

if __name__ == "__main__":
    nb = nbf.v4.new_notebook(metadata={"kernelspec": {
        "name": "python3", "display_name": "Python 3", "language": "python"}})
    make = {"md": nbf.v4.new_markdown_cell, "code": nbf.v4.new_code_cell}
    nb.cells = [make[k](s, id=f"cell-{i}") for i, (k, s) in enumerate(CELLS)]
    NotebookClient(nb, timeout=300, kernel_name="python3").execute()
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                print(out.text)
    path = Path(__file__).resolve().parents[1] / "notebooks/gradient_boosting_tutorial.ipynb"
    nbf.write(nb, path)
