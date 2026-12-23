"""Draw all figures: python scripts/make_figures.py [name ...]. Needs results/ for the examples."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from boostlab import GradientBoosting, Quantile, Tree

ROOT = Path(__file__).resolve().parents[1]
OUT, RES = ROOT / "figures", ROOT / "results"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GREY = "#191919", "#666666", "#a3a3a3"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
    "svg.hashsalt": "boosting", "figure.constrained_layout.use": True,
    "savefig.facecolor": "white"})
FIGURES = {}


def figure(func):
    FIGURES[func.__name__] = func
    return func


def letter(axes):
    for a, ax in zip("abcdefgh", np.ravel(axes)):
        ax.set_title(f"({a}) {ax.get_title(loc='left')}", loc="left")


def truth(x):
    return np.sin(1.3 * x) + 0.6 * (x > 6.5)


def curve_data(n=90, seed=3, sd=0.28):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, n))
    return x[:, None], truth(x) + sd * rng.standard_normal(n)


def dumbbell(ax, labels, a, b, names, fmt="{:.2f}", colors=(GREY, BLUE)):
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#d5d5d5", lw=2.5)
    for v, c, n, m in zip((a, b), colors, names, "so"):
        ax.plot(v, y, m, color=c, ms=7, label=n)
    for yi, u, v in zip(y, a, b):
        for w, o in ((u, v), (v, u)):
            right = w >= o
            ax.annotate(fmt.format(w), (w, yi), (7 if right else -7, 0), va="center",
                        textcoords="offset points", ha="left" if right else "right", fontsize=7.5,
                        color=MUTED)
    ax.set_yticks(y, labels, color=INK)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)


@figure
def stages():
    X, y = curve_data()
    g = np.linspace(0, 10, 600)[:, None]
    m = GradientBoosting(100, 0.3, 2, lam=0).fit(X, y)
    fits, at_data = list(m.staged_predict(g)), list(m.staged_predict(X))
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharex=True, sharey="row")
    for j, k in enumerate((0, 1, 5, 40)):
        a, b = axes[:, j]
        a.plot(g, truth(g), color=GREY, ls="--", lw=1.3, label="true curve")
        a.plot(X, y, "o", color=INK, ms=3, alpha=0.7)
        a.plot(g, fits[k], color=BLUE, label="model")
        a.set_title("start: the mean" if k == 0 else f"after {k} tree{'s' if k > 1 else ''}")
        r = y - at_data[k]
        b.axhline(0, color=GREY, lw=0.8)
        b.plot(X, r, "o", color=ORANGE, ms=3)
        b.plot(g, m.trees_[k].predict(g), color=INK, lw=1.4, label=f"tree {k + 1}")
        b.set_title(f"residuals, SD {r.std():.2f}")
        b.set_xlabel("x")
        b.legend(loc="lower right")
    axes[0, 0].legend(loc="lower left")
    axes[0, 0].set_ylabel("data and model")
    axes[1, 0].set_ylabel("what is left, and the next tree")
    return fig


@figure
def tuning():
    rng = np.random.default_rng(8)

    def make(n, sd=0.7):
        X = rng.uniform(-2, 2, (n, 6))
        f = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.5 * X[:, 3] ** 2
        return X, f + sd * rng.standard_normal(n)

    (X, y), (Xv, yv) = make(500), make(4000)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for eta, c in zip((1.0, 0.3, 0.1, 0.03), (ORANGE, YELLOW, BLUE, AQUA)):
        m = GradientBoosting(400, eta, 3).fit(X, y, (Xv, yv))
        v = 2 * np.array(m.valid_loss_)
        axes[0].plot(np.arange(1, 401), v, color=c, label=f"rate {eta}")
        axes[0].plot(v.argmin() + 1, v.min(), "o", color=c, ms=6)
    axes[0].set(title="Learning rate (dot: best)", ylabel="mean squared error")
    for d, c in zip((1, 2, 4, 8), (AQUA, BLUE, YELLOW, ORANGE)):
        m = GradientBoosting(400, 0.1, d).fit(X, y, (Xv, yv))
        axes[1].plot(np.arange(1, 401), 2 * np.array(m.valid_loss_), color=c, label=f"depth {d}")
    axes[1].set(title="Tree depth, rate 0.1")
    (X, y), (Xv, yv) = make(500, 1.6), make(4000, 1.6)
    m = GradientBoosting(200, 0.1, 4).fit(X, y, (Xv, yv))
    v = 2 * np.array(m.valid_loss_)
    axes[2].plot(2 * np.array(m.train_loss_), color=GREY, label="training data")
    axes[2].plot(v, color=BLUE, label="validation data")
    axes[2].axvline(v.argmin(), color=INK, ls="--", lw=1)
    axes[2].annotate("stop here", (v.argmin(), 0.25), (-52, 0), textcoords="offset points")
    axes[2].set(title="Early stopping, noisier data", ylim=(0, 6))
    for ax in axes:
        ax.set_xlabel("number of trees")
        ax.legend(loc="upper right")
    for ax in axes[:2]:
        ax.set_ylim(0.8, 3.6)
    letter(axes)
    return fig


@figure
def split_search():
    X, y = curve_data(seed=5)
    x, g = X[:, 0], y.mean() - y
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    axes[0].plot(x, y, "o", color=INK, ms=3.5)
    cuts = (x[1:] + x[:-1]) / 2

    def gain(c, lam):
        left = x[None, :] < c[:, None]
        GL, HL = left @ g, left.sum(1)
        G, H = g.sum(), len(g)
        return 0.5 * (GL**2 / (HL + lam) + (G - GL) ** 2 / (H - HL + lam) - G**2 / (H + lam))

    v = gain(cuts, 1.0)
    best = cuts[v.argmax()]
    t = Tree(max_depth=1).fit(X, g, np.ones(len(g)))
    assert np.isclose(t.root.threshold, best)
    axes[0].plot([0, best], [y.mean() + t.root.left.value] * 2, color=BLUE, lw=3)
    axes[0].plot([best, 10], [y.mean() + t.root.right.value] * 2, color=BLUE, lw=3)
    axes[0].axvline(best, color=ORANGE, ls="--", lw=1.4)
    axes[0].set(title="The best single split", xlabel="x", ylabel="y")
    for lam, c in ((0, GREY), (1, BLUE), (20, AQUA)):
        axes[1].plot(cuts, gain(cuts, lam), color=c, label=f"$\\lambda$ = {lam}")
    axes[1].axvline(best, color=ORANGE, ls="--", lw=1.4)
    axes[1].set(title=f"Exact: gain at all {len(cuts)} cuts", xlabel="threshold", ylabel="gain")
    axes[1].legend()
    edges = np.quantile(x, np.linspace(0, 1, 13))
    axes[2].plot(cuts, v, color="#cfe2f8", lw=4)
    axes[2].plot(edges[1:-1], gain(edges[1:-1], 1.0), "o", color=BLUE, ms=7)
    axes[2].set(title="Histogram: 12 bins, 11 cuts", xlabel="threshold", ylabel="gain")
    letter(axes)
    return fig


@figure
def tree_growth():
    """Three growth policies with the same number of leaves (8 or 7)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    level = {(d, i): None for d in range(4) for i in range(2**d)}
    leaf = {(0, 0), (1, 0), (1, 1), (2, 2), (2, 3), (3, 4), (3, 5), (4, 10), (4, 11), (5, 20),
            (5, 21), (2, 0), (2, 1), (3, 0), (3, 1)}
    rules = {0: "x1 < 3", 1: "x4 < 7", 2: "x2 < 1"}
    for ax, nodes, title in [(axes[0], set(level), "Level by level (XGBoost default)"),
                             (axes[1], leaf, "Best leaf first (LightGBM)"),
                             (axes[2], set(level), "Symmetric (CatBoost)")]:
        def pos(d, i):
            return (i + 0.5) / 2**d, -d
        for d, i in nodes:
            x, y = pos(d, i)
            inner = (d + 1, 2 * i) in nodes
            if inner:
                for k in (2 * i, 2 * i + 1):
                    ax.plot(*zip((x, y), pos(d + 1, k)), color=GREY, lw=1.2, zorder=1)
            ax.plot(x, y, "o" if inner else "s", color=BLUE if inner else ORANGE, ms=8, zorder=2)
        if "Symmetric" in title:
            for d, r in rules.items():
                ax.text(1.02, -d, f"all: {r}", fontsize=8, va="center", color=MUTED)
        ax.set(title=title, xlim=(-0.02, 1.25 if "Symmetric" in title else 1.02), ylim=(-5.4, 0.4))
        ax.axis("off")
        ax.set_title(title, loc="left")
    letter(axes)
    fig.supxlabel("blue circles: splits; orange squares: leaves", fontsize=8.5, color=MUTED)
    return fig


@figure
def prediction_interval():
    rng = np.random.default_rng(12)
    x = np.sort(rng.uniform(0, 10, 700))
    y = np.sin(x) + (0.1 + 0.09 * x) * rng.standard_normal(700)
    g = np.linspace(0, 10, 500)[:, None]
    q = {a: GradientBoosting(150, 0.08, 2, Quantile(a), min_child_weight=25).fit(x[:, None], y)
         for a in (0.1, 0.5, 0.9)}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(x, y, "o", color=INK, ms=2.2, alpha=0.45)
    ax.fill_between(g[:, 0], q[0.1].predict(g), q[0.9].predict(g), color=BLUE, alpha=0.2, lw=0,
                    label="10 % to 90 % quantile")
    ax.plot(g, q[0.5].predict(g), color=BLUE, label="median")
    ax.set(xlabel="x", ylabel="y")
    ax.legend(loc="lower left")
    return fig


@figure
def credit():
    a = np.load(RES / "credit_costs.npz")
    t = pd.read_csv(RES / "credit_costs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), width_ratios=[1, 1, 1.05])
    ax = axes[0]
    ax.plot(a["cut"], a["cost"], color=BLUE)
    for c, n, dx in ((1 / 11, "1/11", -8), (0.5, "1/2", -28)):
        v = np.interp(c, a["cut"], a["cost"])
        ax.plot(c, v, "o", color=ORANGE, ms=8)
        ax.annotate(f"p > {n}", (c, v), (dx, 26 if c < 0.3 else -14),
                    textcoords="offset points")
    ax.set(title="Cost depends on the cut-off", xlabel="refuse if p is above",
           ylabel="cost per 1000 applicants")
    ax = axes[1]
    for p, c, n in ((a["p"], BLUE, "log loss"), (a["p_weighted"], ORANGE, "weighted loss")):
        bins = np.quantile(p, np.linspace(0, 1, 16))
        k = np.clip(np.digitize(p, bins) - 1, 0, 14)
        ax.plot([p[k == i].mean() for i in range(15)], [a["y"][k == i].mean() for i in range(15)],
                "o-", color=c, ms=4, label=n)
    ax.plot([0, 0.85], [0, 0.85], color=INK, ls="--", lw=1)
    ax.set(title="Weighting distorts probabilities", xlabel="predicted probability",
           ylabel="share that defaulted")
    ax.legend(loc="upper left")
    t = t.iloc[[5, 0, 1, 2, 3]]
    y = np.arange(5)[::-1]
    axes[2].barh(y, t.cost_per_1000, xerr=1.96 * t.cost_per_1000_se, height=0.55,
                 color=[GREY, GREY, BLUE, BLUE, BLUE], error_kw={"ecolor": INK, "elinewidth": 1})
    for yi, v in zip(y, t.cost_per_1000):
        axes[2].text(v + 18, yi, f"{v:.0f}", va="center", fontsize=8, color=MUTED)
    axes[2].set_yticks(y, ["refuse nobody", "log loss, p > 1/2", "log loss, p > 1/11",
                           "weighted loss, p > 1/2", "custom loss, p > 1/2"], color=INK)
    axes[2].set(title="Three ways to the same cost", xlabel="cost per 1000 applicants (95 % CI)",
                xlim=(0, 640))
    axes[2].grid(axis="y", visible=False)
    letter(axes)
    return fig


@figure
def yield_response():
    a = np.load(RES / "yield_models.npz")
    t = pd.read_csv(RES / "yield_models.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), width_ratios=[1, 1, 1.25])
    for ax, w, n in ((axes[0], "dry", "Dry soil"), (axes[1], "wet", "Moist soil")):
        ax.axvspan(210, 300, color="#f1f1f1", lw=0)
        ax.text(255, 1.95, "no data", ha="center", fontsize=8, color=MUTED)
        ax.plot(a["N"], a[f"truth|{w}"], color=INK, ls="--", lw=1.6, label="truth")
        for m, c, lab in (("Quadratic with all interactions", ORANGE, "quadratic"),
                          ("XGBoost", BLUE, "XGBoost")):
            ax.plot(a["N"], a[f"{m}|{w}"], color=c, label=lab)
        ax.set(title=n, xlabel="nitrogen (kg/ha)", ylim=(1.8, 6.8), xlim=(0, 300))
    axes[0].set_ylabel("yield (t/ha)")
    axes[0].legend(loc="upper left")
    dumbbell(axes[2], t.model, t.random_cv, t.new_fields,
             ["random cross-validation", "error on new fields"], colors=(ORANGE, BLUE))
    axes[2].set(title="Random validation is too optimistic", xlabel="RMSE (t/ha)")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncols=2)
    letter(axes)
    return fig


@figure
def yield_shap():
    a = np.load(RES / "yield_models.npz")
    S, X = a["shap"], a["shap_X"]
    names = ["N", "EC", "elevation", "rain", "moisture"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), width_ratios=[1, 1.4])
    v = np.abs(S).mean(0)
    o = np.argsort(v)
    axes[0].barh([names[i] for i in o], v[o], color=BLUE, height=0.55)
    axes[0].set(title="Average size of each contribution", xlabel="mean |SHAP value| (t/ha)")
    axes[0].grid(axis="y", visible=False)
    axes[0].tick_params(axis="y", colors=INK)
    rng = np.random.default_rng(0)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("m", ["#f2a26b", "#d9d9d9", "#0f4a96"])
    sc = axes[1].scatter(X[:, 0] + rng.uniform(-9, 9, len(X)), S[:, 0], c=X[:, 4], s=6, lw=0,
                         cmap=cmap, vmin=0, vmax=1)
    cb = fig.colorbar(sc, ax=axes[1])
    cb.set_label("soil moisture")
    cb.outline.set_visible(False)
    axes[1].set(title="Nitrogen: contribution to each prediction",
                xlabel="nitrogen (kg/ha, jittered)", ylabel="SHAP value (t/ha)")
    letter(axes)
    return fig


@figure
def click():
    t, r = pd.read_csv(RES / "click_timing.csv"), pd.read_csv(RES / "click_ranking.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), width_ratios=[1.25, 1, 1])
    cols = dict(zip(t.method.unique(), [GREY, BLUE, ORANGE, YELLOW, AQUA]))
    for (n, d), m in zip(t.groupby("method", sort=False), "so^vD"):
        axes[0].loglog(d.rows, d.seconds, marker=m, color=cols[n], label=n, ms=6)
        axes[1].semilogx(d.rows, d.auc, marker=m, color=cols[n], ms=6)
    axes[0].set(title="Training time, 100 trees, 2 cores", xlabel="rows", ylabel="seconds")
    axes[0].legend(loc="upper left", fontsize=7.5)
    axes[0].set_ylim(0.15, 1500)
    axes[1].set(title="Accuracy on new data", xlabel="rows", ylabel="AUC")
    y = np.arange(len(r))[::-1]
    axes[2].barh(y, r.ndcg_at_5, color=[GREY, GREY, BLUE, "#d5d5d5"], height=0.55)
    for yi, v in zip(y, r.ndcg_at_5):
        axes[2].text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=MUTED)
    axes[2].set_yticks(y, r.method, color=INK)
    axes[2].set(title="Ranking 20 results", xlabel="NDCG at 5", xlim=(0, 1))
    axes[2].grid(axis="y", visible=False)
    letter(axes)
    return fig


@figure
def churn():
    t = pd.read_csv(RES / "churn_encoding.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    dumbbell(ax, t.method, t.auc_train, t.auc_test, ["training data", "new customers"],
             fmt="{:.3f}")
    ax.set_xlabel("AUC (mean of 5 simulated data sets)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.15), ncols=2)
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        fig = FIGURES[name]()
        fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)
        print(name)
