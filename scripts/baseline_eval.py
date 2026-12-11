"""Evaluate single-source baselines and the blended priority score against the held-out 2015-2017 crashes.

Input : data/processed/cell_features.gpkg
Output: output/baseline_results.csv (and a printed table)

Metrics (per cell, target = ped/bike crashes 2015-2017):
  spearman    rank correlation between score and target
  capture10   share of target crashes falling in the top 10% of cells by score (random = ~10%)
  Ties are handled fairly: tied cells at the cutoff share the remaining slots equally.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CELLS = ROOT / "data" / "processed" / "cell_features.gpkg"
OUT = ROOT / "output" / "baseline_results.csv"
TOP_FRAC = 0.10


def capture(score, target, frac=TOP_FRAC):
    k = max(int(round(len(score) * frac)), 1)
    order = score.sort_values(ascending=False)
    cutoff = order.iloc[k - 1]
    above = score > cutoff
    tied = score == cutoff
    got = target[above].sum() + (k - above.sum()) / tied.sum() * target[tied].sum()
    return got / target.sum()


def bootstrap_ci(score, target, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(score), len(score))
        s, t = score.iloc[idx].reset_index(drop=True), target.iloc[idx].reset_index(drop=True)
        if t.sum() > 0 and s.nunique() > 1:
            vals.append(fn(s, t))
    return np.percentile(vals, [2.5, 97.5])


if __name__ == "__main__":
    c = gpd.read_file(CELLS, layer="cells")
    y = c["target_test_pedbike"]
    print(f"cells: {len(c)} | test ped/bike crashes: {int(y.sum())} | cells with a test crash: {(y > 0).sum()}")

    rng = np.random.default_rng(1)
    scores = {
        "Random": pd.Series(rng.random(len(c))),
        "City rubric only (max gap score)": c["gap_city_score_max"],
        "Infrastructure need only": c["need"],
        "Exposure only (traffic proxy + campus)": c["exposure"],
        "Crash history only (2008-14)": c["risk"],
        "Blend: risk + need + exposure": c["priority"],
        "Need + exposure (no crash history)": (c["need"] * 0.35 + c["exposure"] * 0.25) / 0.6,
    }
    rows = []
    for name, s in scores.items():
        sp = s.rank().corr(y.rank())  # Spearman = Pearson on average ranks (no scipy needed)
        cap = capture(s, y)
        ci = bootstrap_ci(s, y, capture)
        rows.append({"score": name, "spearman": round(sp, 3), "capture_top10pct": round(cap, 3),
                     "capture_ci_low": round(ci[0], 3), "capture_ci_high": round(ci[1], 3)})
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False))
