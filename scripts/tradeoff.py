"""Trade-off between crash-based risk and the other goals as the blend weights change.

The blend is a decision tool, not just a crash predictor, so crash capture alone understates it. For each weight on
`risk`, the remaining weight is split among need / equity / exposure in their default proportions, and the top 10% of
cells by blended score are measured on four things:
  crash_capture      share of 2015-2017 ped/bike crashes in those cells (higher = better at crash prediction)
  equity_in_top      mean equity index of those cells (all-cell mean is about 0.5)
  gap_share_top20    share of city-flagged gap length in the top 20% of cells
  bad_ramp_share_top20  share of non-compliant / missing ramps in the top 20% of cells
Input : data/processed/cell_features_v2.gpkg    Output: output/tradeoff.csv
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CELLS = ROOT / "data" / "processed" / "cell_features_v2.gpkg"
OUT = ROOT / "output" / "tradeoff.csv"
REST = {"need": 0.20, "equity": 0.15, "exposure_v2": 0.25}  # default proportions of the non-risk weight


def top_idx(score, frac):
    k = max(int(round(len(score) * frac)), 1)
    return np.argsort(-score.values, kind="stable")[:k]


if __name__ == "__main__":
    c = gpd.read_file(CELLS, layer="cells")
    y = c["target_test_pedbike"]
    rest_total = sum(REST.values())
    rows = []
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        score = w * c["risk"] + (1 - w) * sum(REST[k] / rest_total * c[k] for k in REST)
        t10, t20 = top_idx(score, 0.10), top_idx(score, 0.20)
        rows.append({
            "risk_weight": w,
            "crash_capture": round(y.iloc[t10].sum() / y.sum(), 3),
            "equity_in_top": round(c["equity"].iloc[t10].mean(), 3),
            "gap_share_top20": round(c["gap_len_m"].iloc[t20].sum() / c["gap_len_m"].sum(), 3),
            "bad_ramp_share_top20": round(c["ramps_bad"].iloc[t20].sum() / c["ramps_bad"].sum(), 3),
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(f"all-cell mean equity: {c['equity'].mean():.3f}")
    print(res.to_string(index=False))
    for name in ("risk", "need", "equity", "exposure_v2", "priority_v2"):
        sp = c[name].rank().corr(y.rank())
        print(f"{name:12s} spearman with 2015-17 crashes: {sp:+.3f}")
