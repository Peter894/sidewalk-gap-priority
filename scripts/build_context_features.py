"""Add people (Census/CDC) and destination (OpenStreetMap) features to the hex cells and rebuild the blend.

Input : data/processed/cell_features.gpkg  (from build_features.py)
        data/raw/block_groups_2020.geojson, data/raw/acs_block_groups.csv   (ACS 2020-2024, block group)
        data/raw/svi_tracts_2022.geojson                                    (CDC SVI, ACS 2018-2022, tract)
        data/raw/osm_pois.geojson                                           (OpenStreetMap, ODbL)
Output: data/processed/cell_features_v2.gpkg  (layer: cells)   -- the earlier file is left untouched

Method notes
- Block-group counts are spread over hex cells by AREAL INTERPOLATION (assumes people are spread evenly inside a
  block group, which is wrong over water, rail and parks). Shares are computed from the interpolated counts.
- Tract percentages (poverty, disability) are averaged over each cell weighted by overlap area.
- Destination counts are within 400 m of the cell center. OpenStreetMap coverage is uneven.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
CRS = "EPSG:32616"
RADIUS_M = 400
WEIGHTS = {"risk": 0.40, "need": 0.20, "equity": 0.15, "exposure": 0.25}  # sliders in the app

CATEGORIES = {
    "school": {"school", "college", "university"},
    "health": {"hospital", "clinic", "doctors", "pharmacy", "dentist", "physiotherapist", "optometrist"},
    "food": {"supermarket", "convenience", "grocery"},
    "transit": {"bus_stop", "bus_station", "platform"},
    "civic": {"library", "community_centre", "townhall", "social_facility"},
}
AGE65_COLS = [f"age65_{n}" for n in (20, 21, 22, 23, 24, 25, 44, 45, 46, 47, 48, 49)]


def pct(s):
    return s.rank(method="average", pct=True)


def num(s):
    x = pd.to_numeric(s, errors="coerce")
    return x.where(x > -100000)  # Census uses large negative codes for "no estimate"


def interpolate_counts(cells, bgs, cols):
    inter = gpd.overlay(bgs[["GEOID", "bg_area", *cols, "geometry"]], cells[["cell_id", "geometry"]], how="intersection")
    w = inter.geometry.area / inter["bg_area"]
    for c in cols:
        inter[c] = inter[c].fillna(0) * w
    return inter.groupby("cell_id")[cols].sum().reindex(cells["cell_id"]).fillna(0).reset_index(drop=True)


if __name__ == "__main__":
    cells = gpd.read_file(PROC / "cell_features.gpkg", layer="cells")
    f = cells.copy()
    area_km2 = cells.geometry.area / 1e6

    # ---- ACS block groups ----
    bgs = gpd.read_file(RAW / "block_groups_2020.geojson").to_crs(CRS)
    acs = pd.read_csv(RAW / "acs_block_groups.csv", dtype={"GEOID": str})
    for c in acs.columns.difference(["GEOID", "NAME"]):
        acs[c] = num(acs[c])
    bgs = bgs.merge(acs, on="GEOID", how="left")
    bgs["bg_area"] = bgs.geometry.area
    bgs["nov_hh"] = bgs["hh_owner_no_vehicle"].fillna(0) + bgs["hh_renter_no_vehicle"].fillna(0)
    bgs["age65"] = bgs[AGE65_COLS].fillna(0).sum(axis=1)
    est = interpolate_counts(cells, bgs, ["pop_total", "households", "nov_hh", "age65", "age_universe"])
    f["pop_est"] = est["pop_total"].values
    f["pop_density_km2"] = f["pop_est"] / area_km2
    hh = est["households"].values
    low = hh < 20  # too few households for a stable share: use the study-area median instead
    nov_share = pd.Series(np.where(~low, est["nov_hh"].values / np.where(low, 1, hh), np.nan))
    a65_share = pd.Series(np.where(est["age_universe"].values >= 30, est["age65"].values / np.maximum(est["age_universe"].values, 1), np.nan))
    f["nov_share"] = nov_share.fillna(nov_share.median()).values
    f["age65_share"] = a65_share.fillna(a65_share.median()).values
    f["low_population"] = low

    # ---- CDC SVI tracts: poverty and disability, overlap-weighted ----
    svi = gpd.read_file(RAW / "svi_tracts_2022.geojson").to_crs(CRS)
    for c in ("EP_POV150", "EP_DISABL"):
        svi[c] = svi[c].where(svi[c] >= 0)
    inter = gpd.overlay(svi[["EP_POV150", "EP_DISABL", "geometry"]], cells[["cell_id", "geometry"]], how="intersection")
    inter["w"] = inter.geometry.area
    for src, dst in (("EP_POV150", "poverty_pct"), ("EP_DISABL", "disability_pct")):
        ok = inter[inter[src].notna()]
        g = ok.assign(wv=ok[src] * ok["w"]).groupby("cell_id")[["wv", "w"]].sum()
        f[dst] = (g["wv"] / g["w"]).reindex(cells["cell_id"]).values
        f[dst] = f[dst].fillna(f[dst].median())

    # ---- OpenStreetMap destinations within 400 m of each cell center ----
    pois = gpd.read_file(RAW / "osm_pois.geojson").to_crs(CRS)
    buf = gpd.GeoDataFrame({"cell_id": cells["cell_id"], "geometry": cells.geometry.centroid.buffer(RADIUS_M)}, crs=CRS)
    for cat, kinds in CATEGORIES.items():
        p = pois[pois["kind"].isin(kinds)][["geometry"]]
        j = gpd.sjoin(p, buf, predicate="within")
        f[f"{cat}_400"] = cells["cell_id"].map(j.groupby("cell_id").size()).fillna(0).astype(int)
    f["dest_total_400"] = f[[f"{c}_400" for c in CATEGORIES]].sum(axis=1)

    # ---- components (each 0-1; higher = higher priority) ----
    f["equity"] = (pct(f["nov_share"]) + pct(f["age65_share"]) + pct(f["disability_pct"]) + pct(f["poverty_pct"])) / 4
    dest_access = sum(pct(f[f"{c}_400"]) for c in CATEGORIES) / len(CATEGORIES)
    f["exposure_v2"] = (dest_access + pct(f["pop_density_km2"]) + pct(-f["dist_campus_m"])) / 3
    f["priority_v2"] = (WEIGHTS["risk"] * f["risk"] + WEIGHTS["need"] * f["need"]
                        + WEIGHTS["equity"] * f["equity"] + WEIGHTS["exposure"] * f["exposure_v2"])

    out = gpd.GeoDataFrame(f, geometry=cells.geometry, crs=CRS)
    path = PROC / "cell_features_v2.gpkg"
    path.unlink(missing_ok=True)
    out.to_file(path, layer="cells", driver="GPKG")
    print(f"{len(out)} cells -> {path.name}")
    print(f"interpolated population: {f.pop_est.sum():,.0f} (ACS block groups in box: {bgs.pop_total.sum():,.0f}; "
          f"difference is people in block groups that stick out of the study box)")
    print(f"cells with too few households for a stable share: {int(low.sum())}")
    print(out[["pop_density_km2", "nov_share", "age65_share", "poverty_pct", "disability_pct", "dest_total_400"]].describe().round(2).to_string())
    print("cells with at least one destination within 400 m:", int((f.dest_total_400 > 0).sum()))
