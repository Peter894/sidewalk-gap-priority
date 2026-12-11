"""Forward check of the fusion test: predict RECENT bicycle crashes (2025-2026) from the same feature groups.

The recent GRPD Traffic Crashes table has a bicycle flag but no pedestrian flag, so the target here is bicycle
crashes only. Features are unchanged (crash history 2008-2014, infrastructure, destinations, people, campus), so this
tests whether the sources still predict crash locations about a decade after the training years.
Same model, same spatially blocked repeated CV as scripts/fusion_test.py.

Input : data/processed/cell_features_v2.gpkg, data/processed/study_area.gpkg (layer crashes_recent)
Output: output/fusion_forward_results.csv
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

import fusion_test as ft  # same folder; reuses prepare(), GROUPS, oof_predictions(), capture(), spearman()

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "fusion_forward_results.csv"

if __name__ == "__main__":
    c = ft.prepare()
    recent = gpd.read_file(ROOT / "data" / "processed" / "study_area.gpkg", layer="crashes_recent").to_crs(c.crs)
    bike = recent[recent["is_bike"].astype(bool)]
    j = gpd.sjoin(bike[["geometry"]], c[["cell_id", "geometry"]], predicate="within")
    y = c["cell_id"].map(j.groupby("cell_id").size()).fillna(0).values.astype(float)
    print(f"recent bike crashes in cells: {int(y.sum())} across {(y > 0).sum()} of {len(c)} cells")

    sets = {f"{g} only": cols for g, cols in ft.GROUPS.items()}
    all_cols = [col for cols in ft.GROUPS.values() for col in cols]
    sets["ALL sources fused"] = all_cols
    sets["fused, no crash history"] = [col for g, cols in ft.GROUPS.items() if g != "crash history" for col in cols]

    per = {n: {"spearman": [], "capture10": [], "deviance": []} for n in sets}
    for r in range(ft.N_REPEATS):
        for name, cols in sets.items():
            rng = np.random.default_rng(1000 + r)
            p = ft.oof_predictions(c[cols].values, y, c["block"], rng)
            per[name]["spearman"].append(ft.spearman(p, y))
            per[name]["capture10"].append(ft.capture(p, y))
            per[name]["deviance"].append(mean_poisson_deviance(y + 1e-9, np.maximum(p, 1e-9)))
    rows = [{"feature_set": n, "n_features": len(sets[n]),
             **{f"{m}_mean": round(float(np.mean(v)), 3) for m, v in d.items()},
             **{f"{m}_sd": round(float(np.std(v)), 3) for m, v in d.items()}} for n, d in per.items()]
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(res[["feature_set", "spearman_mean", "spearman_sd", "capture10_mean", "capture10_sd", "deviance_mean"]].to_string(index=False))
    diff = np.array(per["ALL sources fused"]["capture10"]) - np.array(per["crash history only"]["capture10"])
    print(f"\nfused minus crash-history-only capture10: mean {diff.mean():+.3f}; fused better in {(diff > 0).mean():.0%} of repeats")
