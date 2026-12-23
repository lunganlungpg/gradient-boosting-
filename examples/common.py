"""Helpers shared by the examples."""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED, THREADS = 13173, 2


def summarise(rows, by):
    """Mean and standard error over repeats of every numeric column."""
    t = pd.DataFrame(rows)
    values = [c for c in t.columns if c not in [*by, "repeat"]]
    g = t.groupby(by, sort=False)
    out = g[values].mean()
    for c in values:
        out[f"{c}_se"] = g[c].std(ddof=1) / np.sqrt(g[c].count())
    return out.reset_index()


def save(name, table, **arrays):
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.5g")
    if arrays:
        np.savez_compressed(RESULTS / f"{name}.npz", **arrays)
    print(f"\n[{name}]\n{table.to_string(index=False, float_format='%.4g')}", flush=True)
