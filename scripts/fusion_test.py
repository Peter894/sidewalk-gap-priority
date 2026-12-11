"""Does fusing data sources predict later pedestrian/bike crashes better than any single source?

Target  : ped/bike crashes per hex cell in 2015-2017 (held-out years)
Features: from cell_features_v2.gpkg, grouped by source (crash history 2008-14, infrastructure, destinations,
          people, campus). Crash-history features use 2008-2014 only, so no target leakage.
Model   : regularized Poisson regression (counts), same settings for every feature set (no per-set tuning).
CV      : spatially blocked, repeated. Cells are grouped into 800 m x 800 m blocks; whole blocks are held out,
          so a test cell's neighbors are not in the training data. 5 folds x 20 random repeats.
Outputs : output/fusion_test_results.csv, output/fusion_test_paired.csv
Metrics (out-of-fold, computed per repeat then averaged): spearman, capture10 (share of target crashes in the
         top 10% of cells by predicted score), poisson deviance (lower is better).
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CELLS = ROOT / "data" / "processed" / "cell_features_v2.gpkg"
OUT = ROOT / "output"
BLOCK_M, N_FOLDS, N_REPEATS, TOP = 800, 5, 20, 0.10

GROUPS = {
    "crash history": ["l_pedbike_train", "l_pedbike_train_injury", "l_allcrash_train"],
    "infrastructure": ["l_gap_len_m", "l_ramps_bad", "ramps_bad_share", "sidewalk_density_km_km2", "gap_city_score_max"],
    "destinations": ["l_school_400", "l_health_400", "l_food_400", "l_transit_400", "l_civic_400"],
    "people": ["l_pop_density_km2", "nov_share", "age65_share", "poverty_pct", "disability_pct"],
    "campus": ["dist_campus_km", "on_campus_corridor"],
}


def capture(score, y, frac=TOP):
    k = max(int(round(len(score) * frac)), 1)
    top = np.argsort(-score, kind="stable")[:k]
    return y[top].sum() / y.sum()


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def prepare():
    c = gpd.read_file(CELLS, layer="cells")
    for col in ("pedbike_train", "pedbike_train_injury", "allcrash_train", "gap_len_m", "ramps_bad", "pop_density_km2"):
        c["l_" + col] = np.log1p(c[col])
    for cat in ("school", "health", "food", "transit", "civic"):
        c[f"l_{cat}_400"] = np.log1p(c[f"{cat}_400"])
    c["dist_campus_km"] = c["dist_campus_m"] / 1000
    c["on_campus_corridor"] = c["on_campus_corridor"].astype(int)
    cen = c.geometry.centroid
    c["block"] = (np.floor(cen.x / BLOCK_M).astype(int).astype(str) + "_" + np.floor(cen.y / BLOCK_M).astype(int).astype(str))
    return c


def oof_predictions(X, y, blocks, rng):
    """One repeat of spatially blocked K-fold: returns out-of-fold predictions for every cell."""
    ub = blocks.unique()
    fold_of = dict(zip(rng.permutation(ub), np.arange(len(ub)) % N_FOLDS))
    fold = blocks.map(fold_of).values
    pred = np.zeros(len(y))
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


if __name__ == "__main__":
    c = prepare()
    y = c["target_test_pedbike"].values.astype(float)
    print(f"cells: {len(c)} | spatial blocks: {c.block.nunique()} | target crashes: {int(y.sum())} in {(y > 0).sum()} cells")

    sets = {f"{g} only": cols for g, cols in GROUPS.items()}
    all_cols = [col for cols in GROUPS.values() for col in cols]
    sets["ALL sources fused"] = all_cols
    sets["fused, no crash history"] = [col for g, cols in GROUPS.items() if g != "crash history" for col in cols]
    for g in GROUPS:
        sets[f"fused minus {g}"] = [col for gg, cols in GROUPS.items() if gg != g for col in cols]

    per_repeat = {name: {"spearman": [], "capture10": [], "deviance": []} for name in sets}
    for r in range(N_REPEATS):
        for name, cols in sets.items():
            rng = np.random.default_rng(1000 + r)  # same fold split for every feature set within a repeat
            p = oof_predictions(c[cols].values, y, c["block"], rng)
            per_repeat[name]["spearman"].append(spearman(p, y))
            per_repeat[name]["capture10"].append(capture(p, y))
            per_repeat[name]["deviance"].append(mean_poisson_deviance(y + 1e-9, np.maximum(p, 1e-9)))

    rows = []
    for name, d in per_repeat.items():
        rows.append({"feature_set": name, "n_features": len(sets[name]),
                     **{f"{m}_mean": round(float(np.mean(v)), 3) for m, v in d.items()},
                     **{f"{m}_sd": round(float(np.std(v)), 3) for m, v in d.items()}})
    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "fusion_test_results.csv", index=False)
    show = res[["feature_set", "n_features", "spearman_mean", "spearman_sd", "capture10_mean", "capture10_sd", "deviance_mean"]]
    print(show.to_string(index=False))

    # paired comparison: fused vs each single source, same folds within each repeat
    pair = []
    for g in GROUPS:
        for m in ("spearman", "capture10"):
            diff = np.array(per_repeat["ALL sources fused"][m]) - np.array(per_repeat[f"{g} only"][m])
            pair.append({"fused_vs": f"{g} only", "metric": m, "mean_gain": round(diff.mean(), 3),
                         "share_of_repeats_fused_better": round(float((diff > 0).mean()), 2)})
    pair = pd.DataFrame(pair)
    pair.to_csv(OUT / "fusion_test_paired.csv", index=False)
    print()
    print(pair.to_string(index=False))
