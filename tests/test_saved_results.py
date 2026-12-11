"""Checks that the saved result tables and the processed data still match the numbers reported in docs/paper.md.

Run:  pytest -q      (reads files only; takes a couple of seconds)
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_grid_and_target_counts():
    c = gpd.read_file(ROOT / "data" / "processed" / "cell_features_v2.gpkg", layer="cells")
    assert len(c) == 908
    assert int(c["pedbike_train"].sum()) == 564
    assert int(c["target_test_pedbike"].sum()) == 270
    assert int((c["target_test_pedbike"] > 0).sum()) == 144


def test_main_fusion_comparison_at_85m():
    s = pd.read_csv(ROOT / "output" / "sensitivity_hex_size.csv")
    s = s[s["hex_size_m"] == 85].set_index("feature_set")
    assert s.loc["crash history only", "spearman"] == 0.446
    assert s.loc["ALL sources fused", "spearman"] == 0.455
    assert s.loc["ALL sources fused", "capture10"] == 0.646


def test_paired_difference_includes_zero_at_every_size():
    d = pd.read_csv(ROOT / "output" / "fusion_differences_ci.csv")
    fused = d[d["comparison"].str.startswith("ALL")]
    assert len(fused) == 10
    assert not fused["ci_excludes_zero"].any()
    row = fused[(fused.hex_size_m == 85) & (fused.metric == "spearman")].iloc[0]
    assert (row.mean_diff, row.ci_low, row.ci_high) == (0.010, -0.006, 0.027)


def test_baseline_table_matches_current_grid():
    b = pd.read_csv(ROOT / "output" / "baseline_results.csv").set_index("score")
    assert b.loc["Crash history only (2008-14)", "spearman"] == 0.458
    assert b.loc["Blend: risk + need + exposure", "spearman"] == 0.351
