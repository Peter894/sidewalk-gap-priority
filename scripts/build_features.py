"""Build per-cell features and the three priority components (risk, need, exposure) on the hex grid.

Input : data/processed/study_area.gpkg, data/processed/grid.gpkg, config/campus_anchors.csv
Output: data/processed/cell_features.gpkg  (layer: cells)

Leakage rule: anything built from crashes uses the TRAIN years (2008-2014) only. The TEST years (2015-2017)
appear only as the evaluation target (column `target_test_pedbike`).
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "data" / "processed" / "study_area.gpkg"
GRID = ROOT / "data" / "processed" / "grid.gpkg"
OUT = ROOT / "data" / "processed" / "cell_features.gpkg"
CRS = "EPSG:32616"
HEX_LAYER = "hex_85m"
WALK_RADIUS_M = 800
CORRIDOR_BUFFER_M = 150

# Default blend weights (risk, need, exposure). The Streamlit app will expose these as sliders.
WEIGHTS = {"risk": 0.40, "need": 0.35, "exposure": 0.25}


def pct(s):
    """Percentile rank in [0, 1]; ties share the average rank."""
    return s.rank(method="average", pct=True)


def count_points(grid, pts, name):
    j = gpd.sjoin(pts[["geometry"]], grid[["cell_id", "geometry"]], predicate="within")
    return grid["cell_id"].map(j.groupby("cell_id").size()).fillna(0).astype(int).rename(name)


def line_length_by_cell(grid, lines, name):
    inter = gpd.overlay(lines[["geometry"]], grid[["cell_id", "geometry"]], how="intersection", keep_geom_type=True)
    inter["len"] = inter.geometry.length
    return grid["cell_id"].map(inter.groupby("cell_id")["len"].sum()).fillna(0.0).rename(name)


if __name__ == "__main__":
    grid = gpd.read_file(GRID, layer=HEX_LAYER)[["cell_id", "geometry"]]
    crashes = gpd.read_file(STUDY, layer="crashes")
    ramps = gpd.read_file(STUDY, layer="ramps")
    sidewalks = gpd.read_file(STUDY, layer="sidewalks")
    gaps = gpd.read_file(STUDY, layer="gaps")
    anchors = pd.read_csv(ROOT / "config" / "campus_anchors.csv")
    anchors = gpd.GeoDataFrame(anchors, geometry=gpd.points_from_xy(anchors.lon, anchors.lat), crs="EPSG:4326").to_crs(CRS)

    f = grid.copy()
    area_km2 = grid.geometry.area / 1e6

    # ---- crashes (train years for features; test years as target only) ----
    train, test = crashes[crashes.split == "train"], crashes[crashes.split == "test"]
    f["pedbike_train"] = count_points(grid, train[train.is_pedbike], "pedbike_train")
    f["pedbike_train_injury"] = count_points(grid, train[train.is_pedbike & (train.CRASHSEVER != "Property Damage Only")], "x")
    f["allcrash_train"] = count_points(grid, train, "allcrash_train")  # traffic-activity proxy
    f["target_test_pedbike"] = count_points(grid, test[test.is_pedbike], "target")

    # ---- infrastructure ----
    f["sidewalk_len_m"] = line_length_by_cell(grid, sidewalks, "sidewalk_len_m")
    f["sidewalk_density_km_km2"] = f["sidewalk_len_m"] / 1000 / area_km2
    f["ramps_total"] = count_points(grid, ramps, "ramps_total")
    bad = ramps[ramps.ramp_status.isin(["noncompliant", "no_ramp"])]
    f["ramps_bad"] = count_points(grid, bad, "ramps_bad")
    f["ramps_bad_share"] = (f["ramps_bad"] / f["ramps_total"].replace(0, np.nan)).fillna(0)

    # gaps: length per cell, plus city rubric score (max of gaps that touch the cell)
    f["gap_len_m"] = line_length_by_cell(grid, gaps, "gap_len_m")
    inter = gpd.overlay(gaps[["city_score", "geometry"]], grid, how="intersection", keep_geom_type=True)
    f["gap_city_score_max"] = grid["cell_id"].map(inter.groupby("cell_id")["city_score"].max()).fillna(0)

    # ---- campus proximity ----
    cent = grid.geometry.centroid
    d = pd.concat([cent.distance(g) for g in anchors.geometry], axis=1)
    f["dist_campus_m"] = d.min(axis=1)
    f["near_campus"] = f["dist_campus_m"] <= WALK_RADIUS_M
    # crude corridor: straight line between the two anchors (a real walking route comes later)
    corridor = LineString([anchors.geometry.iloc[0], anchors.geometry.iloc[1]]).buffer(CORRIDOR_BUFFER_M)
    f["on_campus_corridor"] = grid.geometry.intersects(corridor)

    # ---- priority components, each 0-1 ----
    f["risk"] = pct(np.log1p(f["pedbike_train"]) + 0.5 * np.log1p(f["pedbike_train_injury"]))
    # need: more gap length, more bad ramps, thinner sidewalk coverage => higher need
    f["need"] = (pct(f["gap_len_m"]) + pct(f["ramps_bad"]) + pct(-f["sidewalk_density_km_km2"])) / 3
    # exposure: traffic-activity proxy and closeness to the campuses
    f["exposure"] = (pct(f["allcrash_train"]) + pct(-f["dist_campus_m"])) / 2
    f["priority"] = sum(WEIGHTS[k] * f[k] for k in WEIGHTS)

    out = gpd.GeoDataFrame(f, geometry=grid.geometry, crs=CRS)
    OUT.unlink(missing_ok=True)
    out.to_file(OUT, layer="cells", driver="GPKG")
    print(f"{len(out)} cells -> {OUT.name}")
    print(out[["pedbike_train", "target_test_pedbike", "sidewalk_density_km_km2", "ramps_bad", "gap_len_m",
               "dist_campus_m"]].describe().round(1).to_string())
    print("cells near a campus:", int(out.near_campus.sum()), "| on corridor:", int(out.on_campus_corridor.sum()),
          "| with a city gap:", int((out.gap_len_m > 0).sum()))
