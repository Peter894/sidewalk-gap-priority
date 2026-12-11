"""Forward check: do scores built only from 2008-2017 data line up with 2025-2026 BICYCLE crashes?

Input : data/processed/cell_features.gpkg, data/processed/study_area.gpkg (layer crashes_recent)
Output: output/forward_check_results.csv

Why bicycle only: the 2025-2026 GRPD table has no pedestrian flag. Nothing from 2025-2026 is used to build the scores.
Caveat: the old and new crash sources may differ in definitions and coverage (not verified), so treat as a robustness
check, not proof.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from baseline_eval import bootstrap_ci, capture

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "forward_check_results.csv"


def pct(s):
    return s.rank(method="average", pct=True)


if __name__ == "__main__":
    cells = gpd.read_file(ROOT / "data" / "processed" / "cell_features.gpkg", layer="cells")
    recent = gpd.read_file(ROOT / "data" / "processed" / "study_area.gpkg", layer="crashes_recent")
    bikes = recent[recent.is_bike]

    j = gpd.sjoin(bikes[["geometry"]], cells[["cell_id", "geometry"]], predicate="within")
    y = cells["cell_id"].map(j.groupby("cell_id").size()).fillna(0)
    ja = gpd.sjoin(recent[["geometry"]], cells[["cell_id", "geometry"]], predicate="within")
    y_all = cells["cell_id"].map(ja.groupby("cell_id").size()).fillna(0)
    print(f"2025-26 in study cells: {len(ja)} crashes ({int(y.sum())} bicycle) | cells with a bike crash: {(y > 0).sum()}")

    # history from ALL of 2008-2017 (train + test years are both in the past now)
    hist = cells["pedbike_train"] + cells["target_test_pedbike"]
    risk_all = pct(np.log1p(hist))
    blend_all = 0.40 * risk_all + 0.35 * cells["need"] + 0.25 * cells["exposure"]
    rng = np.random.default_rng(1)
    scores = {
        "Random": pd.Series(rng.random(len(cells))),
        "City rubric only (max gap score)": cells["gap_city_score_max"],
        "Infrastructure need only": cells["need"],
        "Exposure only (old traffic proxy + campus)": cells["exposure"],
        "Crash history only (ped/bike 2008-17)": risk_all,
        "Blend: risk + need + exposure": blend_all,
    }
    rows = []
    for name, s in scores.items():
        ci = bootstrap_ci(s, y, capture)
        rows.append({"score": name, "spearman_vs_bike_2025_26": round(s.rank().corr(y.rank()), 3),
                     "capture_top10pct": round(capture(s, y), 3), "ci_low": round(ci[0], 3), "ci_high": round(ci[1], 3)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False))
    print("\nAlso: correlation of 2008-17 ped/bike history with ALL 2025-26 crashes per cell (activity check):",
          round(hist.rank().corr(y_all.rank()), 3))
