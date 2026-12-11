"""Hex-size sensitivity and block-bootstrap confidence intervals for the fusion test.

For each hexagon size (center-to-vertex, meters) this script rebuilds the cell features from the processed layers,
runs the same spatially blocked repeated CV as scripts/fusion_test.py, and reports:
  - mean metrics across CV repeats (rank correlation, share of held-out crashes in the top 10% of cells)
  - 95% confidence intervals from a BLOCK BOOTSTRAP of out-of-fold predictions averaged over repeats:
    whole spatial blocks are resampled with replacement, so neighboring cells stay together.
  - paired differences (fused minus crash-history-only, and fused-without-crash-history minus crash-history-only)
    with their own bootstrap intervals.

Notes
- Block edge = 4 x hex size (800 m at 200 m), so blocks hold a similar number of cells at every size.
- Destination counts always use a fixed 400 m radius; only the hex grid changes.
- At 85 m the rebuilt features are checked against data/processed/cell_features_v2.gpkg.
Outputs: output/sensitivity_hex_size.csv, output/fusion_differences_ci.csv
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

import fusion_test as ft
from build_context_features import AGE65_COLS, CATEGORIES, interpolate_counts, num
from build_features import count_points, line_length_by_cell
from build_grid_and_map import BBOX_LONLAT, hex_grid

ROOT = Path(__file__).resolve().parent.parent
RAW, PROC, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "output"
CRS = "EPSG:32616"
SIZES = [85, 150, 200, 300, 400]
N_BOOT = 2000
CORRIDOR_BUFFER_M, RADIUS_M = 150, 400


def load_layers():
    L = {n: gpd.read_file(PROC / "study_area.gpkg", layer=n) for n in ("crashes", "ramps", "sidewalks", "gaps")}
    a = pd.read_csv(ROOT / "config" / "campus_anchors.csv")
    L["anchors"] = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.lon, a.lat), crs="EPSG:4326").to_crs(CRS)
    bgs = gpd.read_file(RAW / "block_groups_2020.geojson").to_crs(CRS)
    acs = pd.read_csv(RAW / "acs_block_groups.csv", dtype={"GEOID": str})
    for c in acs.columns.difference(["GEOID", "NAME"]):
        acs[c] = num(acs[c])
    bgs = bgs.merge(acs, on="GEOID", how="left")
    bgs["bg_area"] = bgs.geometry.area
    bgs["nov_hh"] = bgs["hh_owner_no_vehicle"].fillna(0) + bgs["hh_renter_no_vehicle"].fillna(0)
    bgs["age65"] = bgs[AGE65_COLS].fillna(0).sum(axis=1)
    L["bgs"] = bgs
    svi = gpd.read_file(RAW / "svi_tracts_2022.geojson").to_crs(CRS)
    for c in ("EP_POV150", "EP_DISABL"):
        svi[c] = svi[c].where(svi[c] >= 0)
    L["svi"] = svi
    L["pois"] = gpd.read_file(RAW / "osm_pois.geojson").to_crs(CRS)
    return L


def build_cells(L, size):
    study = gpd.GeoSeries([box(*BBOX_LONLAT)], crs="EPSG:4326").to_crs(CRS).iloc[0]
    grid = gpd.GeoDataFrame({"geometry": hex_grid(study.bounds, size)}, crs=CRS)
    grid = grid[grid.intersects(study)].reset_index(drop=True)
    grid["cell_id"] = grid.index
    area_km2 = grid.geometry.area / 1e6
    f = grid.copy()

    cr = L["crashes"]
    train, test = cr[cr.split == "train"], cr[cr.split == "test"]
    f["pedbike_train"] = count_points(grid, train[train.is_pedbike], "x")
    f["pedbike_train_injury"] = count_points(grid, train[train.is_pedbike & (train.CRASHSEVER != "Property Damage Only")], "x")
    f["allcrash_train"] = count_points(grid, train, "x")
    f["target_test_pedbike"] = count_points(grid, test[test.is_pedbike], "x")

    f["sidewalk_len_m"] = line_length_by_cell(grid, L["sidewalks"], "x")
    f["sidewalk_density_km_km2"] = f["sidewalk_len_m"] / 1000 / area_km2
    ramps = L["ramps"]
    f["ramps_total"] = count_points(grid, ramps, "x")
    f["ramps_bad"] = count_points(grid, ramps[ramps.ramp_status.isin(["noncompliant", "no_ramp"])], "x")
    f["ramps_bad_share"] = (f["ramps_bad"] / f["ramps_total"].replace(0, np.nan)).fillna(0)
    gaps = L["gaps"]
    f["gap_len_m"] = line_length_by_cell(grid, gaps, "x")
    inter = gpd.overlay(gaps[["city_score", "geometry"]], grid, how="intersection", keep_geom_type=True)
    f["gap_city_score_max"] = grid["cell_id"].map(inter.groupby("cell_id")["city_score"].max()).fillna(0)

    anchors = L["anchors"]
    cent = grid.geometry.centroid
    f["dist_campus_m"] = pd.concat([cent.distance(g) for g in anchors.geometry], axis=1).min(axis=1)
    corridor = LineString([anchors.geometry.iloc[0], anchors.geometry.iloc[1]]).buffer(CORRIDOR_BUFFER_M)
    f["on_campus_corridor"] = grid.geometry.intersects(corridor)

    # people
    est = interpolate_counts(grid, L["bgs"], ["pop_total", "households", "nov_hh", "age65", "age_universe"])
    f["pop_density_km2"] = est["pop_total"].values / area_km2
    hh = est["households"].values
    low = hh < 20
    nov = pd.Series(np.where(~low, est["nov_hh"].values / np.where(low, 1, hh), np.nan))
    a65 = pd.Series(np.where(est["age_universe"].values >= 30, est["age65"].values / np.maximum(est["age_universe"].values, 1), np.nan))
    f["nov_share"] = nov.fillna(nov.median()).values
    f["age65_share"] = a65.fillna(a65.median()).values
    ov = gpd.overlay(L["svi"][["EP_POV150", "EP_DISABL", "geometry"]], grid[["cell_id", "geometry"]], how="intersection")
    ov["w"] = ov.geometry.area
    for src, dst in (("EP_POV150", "poverty_pct"), ("EP_DISABL", "disability_pct")):
        ok = ov[ov[src].notna()]
        g = ok.assign(wv=ok[src] * ok["w"]).groupby("cell_id")[["wv", "w"]].sum()
        f[dst] = (g["wv"] / g["w"]).reindex(grid["cell_id"]).values
        f[dst] = f[dst].fillna(f[dst].median())

    # destinations within 400 m of the cell center
    buf = gpd.GeoDataFrame({"cell_id": grid["cell_id"], "geometry": cent.buffer(RADIUS_M)}, crs=CRS)
    for cat, kinds in CATEGORIES.items():
        p = L["pois"][L["pois"]["kind"].isin(kinds)][["geometry"]]
        j = gpd.sjoin(p, buf, predicate="within")
        f[f"{cat}_400"] = grid["cell_id"].map(j.groupby("cell_id").size()).fillna(0).astype(int)
    return f


def add_model_columns(f, size):
    for col in ("pedbike_train", "pedbike_train_injury", "allcrash_train", "gap_len_m", "ramps_bad", "pop_density_km2"):
        f["l_" + col] = np.log1p(f[col])
    for cat in CATEGORIES:
        f[f"l_{cat}_400"] = np.log1p(f[f"{cat}_400"])
    f["dist_campus_km"] = f["dist_campus_m"] / 1000
    f["on_campus_corridor"] = f["on_campus_corridor"].astype(int)
    cen, blk = f.geometry.centroid, 4 * size
    f["block"] = np.floor(cen.x / blk).astype(int).astype(str) + "_" + np.floor(cen.y / blk).astype(int).astype(str)
    return f


def oof_mean(c, cols, y, repeats):
    """Out-of-fold predictions averaged over CV repeats, plus per-repeat metrics."""
    preds, sp, cap = [], [], []
    for r in range(repeats):
        rng = np.random.default_rng(1000 + r)
        p = ft.oof_predictions(c[cols].values, y, c["block"], rng)
        preds.append(p)
        sp.append(ft.spearman(p, y))
        cap.append(ft.capture(p, y))
    return np.mean(preds, axis=0), sp, cap


def block_bootstrap(blocks, y, preds, n_boot, seed=7):
    """preds: dict name -> averaged OOF predictions. Returns per-name metric samples and paired difference samples."""
    rng = np.random.default_rng(seed)
    ub = blocks.unique()
    idx_by = {b: np.where(blocks.values == b)[0] for b in ub}
    out = {n: {"spearman": [], "capture10": []} for n in preds}
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        idx = np.concatenate([idx_by[b] for b in pick])
        yy = y[idx]
        if yy.sum() == 0:
            continue
        for n, p in preds.items():
            pp = p[idx]
            out[n]["spearman"].append(ft.spearman(pp, yy))
            out[n]["capture10"].append(ft.capture(pp, yy))
    return {n: {m: np.array(v) for m, v in d.items()} for n, d in out.items()}


def ci(a):
    return np.percentile(a, [2.5, 97.5])


if __name__ == "__main__":
    L = load_layers()
    keep = {"crash history only": ft.GROUPS["crash history"], "destinations only": ft.GROUPS["destinations"]}
    all_cols = [c for cols in ft.GROUPS.values() for c in cols]
    keep["fused, no crash history"] = [c for g, cols in ft.GROUPS.items() if g != "crash history" for c in cols]
    keep["ALL sources fused"] = all_cols

    rows, diffs = [], []
    for size in SIZES:
        f = build_cells(L, size)
        if size == 85:
            ref = gpd.read_file(PROC / "cell_features_v2.gpkg", layer="cells")
            chk = ["pedbike_train", "target_test_pedbike", "gap_len_m", "ramps_bad", "school_400", "transit_400"]
            same = len(ref) == len(f) and all(np.allclose(ref[c].values, f[c].values) for c in chk) and \
                np.allclose(ref["nov_share"].values, f["nov_share"].values) and np.allclose(ref["poverty_pct"].values, f["poverty_pct"].values)
            print(f"[check] rebuilt 85 m features reproduce cell_features_v2: {same}")
        f = add_model_columns(f, size)
        y = f["target_test_pedbike"].values.astype(float)
        print(f"size {size} m: {len(f)} cells, {f.block.nunique()} blocks, {int(y.sum())} target crashes in {(y > 0).sum()} cells", flush=True)

        preds, per = {}, {}
        for name, cols in keep.items():
            preds[name], sp, cap = oof_mean(f, cols, y, ft.N_REPEATS)
            per[name] = (np.mean(sp), np.mean(cap))
        bs = block_bootstrap(f["block"], y, preds, N_BOOT)
        for name in keep:
            lo_s, hi_s = ci(bs[name]["spearman"])
            lo_c, hi_c = ci(bs[name]["capture10"])
            rows.append({"hex_size_m": size, "n_cells": len(f), "n_blocks": f.block.nunique(), "feature_set": name,
                         "spearman": round(per[name][0], 3), "spearman_ci_low": round(lo_s, 3), "spearman_ci_high": round(hi_s, 3),
                         "capture10": round(per[name][1], 3), "capture10_ci_low": round(lo_c, 3), "capture10_ci_high": round(hi_c, 3)})
        for other in ("ALL sources fused", "fused, no crash history"):
            for m in ("spearman", "capture10"):
                d = bs[other][m] - bs["crash history only"][m]
                lo, hi = ci(d)
                diffs.append({"hex_size_m": size, "comparison": f"{other} minus crash history only", "metric": m,
                              "mean_diff": round(float(d.mean()), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                              "ci_excludes_zero": bool(lo > 0 or hi < 0)})

    OUT.mkdir(exist_ok=True)
    res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    res.to_csv(OUT / "sensitivity_hex_size.csv", index=False)
    dif.to_csv(OUT / "fusion_differences_ci.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", res.to_string(index=False))
    print("\n", dif.to_string(index=False))
