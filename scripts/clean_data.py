"""Clean the raw City of Grand Rapids layers and write one GeoPackage in a metric CRS.

Input : data/raw/*.geojson   (from scripts/download_data.py, WGS84)
Output: data/processed/study_area.gpkg  (EPSG:32616, UTM 16N, meters)

Cleaning is deliberately conservative: codes whose meaning is undocumented (sidewalk CONDITION and STATUS)
are kept raw and flagged, not interpreted.
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed" / "study_area.gpkg"
CRS = "EPSG:32616"

TRAIN_LAST_YEAR = 2014  # train 2008-2014, test 2015-2017


def read(name):
    return gpd.read_file(RAW / f"{name}.geojson").to_crs(CRS)


def to_dt(s):
    """ArcGIS dates arrive as epoch milliseconds."""
    return pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="ms", utc=True)


def clean_crashes(g):
    keep = ["OBJECTID", "YEAR", "CRASHDATE", "HOUR", "DAYOFWEEK", "PEDESTRIAN", "BIKE", "CRASHSEVER",
            "LIGHTING", "INTERNAME", "SPEEDLIMIT", "WEATHER", "NUMOFINJ", "NUMOFKILL", "geometry"]
    g = g[keep].copy()
    g["is_ped"] = g["PEDESTRIAN"].eq("Yes")
    g["is_bike"] = g["BIKE"].eq("Yes")
    g["is_pedbike"] = g["is_ped"] | g["is_bike"]
    g["split"] = g["YEAR"].le(TRAIN_LAST_YEAR).map({True: "train", False: "test"})
    g["dark"] = g["LIGHTING"].fillna("").str.startswith("Dark")
    return g


RAMP_MAP = {
    "ADA_COMP": "compliant", "COMPLIANT": "compliant",
    "ADA_NONCOMP": "noncompliant", "NCOMPLIANT": "noncompliant",
    "ADA_NONCOMP_INF": "noncompliant_infeasible",
    "NO_RAMP": "no_ramp", "REM": "removed",
}


def clean_ramps(g):
    g = g.copy()
    g["ramp_status"] = g["RAMP_DESC"].str.strip().str.upper().map(RAMP_MAP).fillna("unknown")
    for c in ("LAST_DATE", "Installed_Date"):
        g[c] = to_dt(g[c])
    return g[["OBJECTID", "ASSET_ID", "LOCATION", "ramp_status", "RAMP_DESC", "LAST_DATE",
              "Installed_Date", "Current_LOS", "geometry"]]


def clean_sidewalks(g):
    g = g.copy()
    g["length_m"] = g.geometry.length
    g["year_built_missing"] = g["YEAR_BUILT"].isna()
    # CONDITION / STATUS codes ('0', '1', '3', '4', 'COMPLIANT', ...) have no documentation we could find.
    g["condition_documented"] = False
    for c in ("InspectionDate", "EDATE"):
        g[c] = to_dt(g[c])
    return g[["OBJECTID", "WIDTH", "YEAR_BUILT", "year_built_missing", "MATERIAL", "STATUS", "CONDITION",
              "condition_documented", "NEBRH", "WARD", "InspectionDate", "length_m", "geometry"]]


GAP_RENAMES = {
    "OBJECTID_1": "OBJECTID", "FULLNAME": "street",
    "DemosnstratedNeed_Scr": "need_scr", "Tranist_Scr": "transit_scr", "Commercial_Scr": "destination_scr",
    "School_Scr": "school_scr", "Walk_Scr": "walk_scr", "Continuity": "continuity_scr",
    "Funding_Scr": "funding_scr", "MajorMinor_Scr": "road_class_scr", "Infrastructure_Scr": "infrastructure_scr",
    "Community_Scr": "community_scr", "WeightedRate_Scr": "city_score", "Applicable": "applicable",
    "Status": "status", "NOF": "neighborhood_of_focus", "Ward": "ward", "FY_Assigned": "fy_assigned",
}


def clean_gaps(g):
    g = g.rename(columns=GAP_RENAMES)
    g["length_m"] = g.geometry.length
    g["neighborhood_of_focus"] = g["neighborhood_of_focus"].eq("Yes")
    keep = ["OBJECTID", "FACILITYID", "street", *[c for c in GAP_RENAMES.values() if c.endswith("_scr")],
            "city_score", "applicable", "status", "neighborhood_of_focus", "ward", "fy_assigned", "length_m", "geometry"]
    return g[list(dict.fromkeys(keep))]


def clean_recent_crashes():
    """GRPD Traffic Crashes table (2025-2026): build points from Latitude/Longitude, drop missing (0/blank).

    This table has NO pedestrian flag, only Bicycle_Involved, so it supports a bicycle-only recent check.
    """
    df = pd.read_csv(RAW / "traffic_crashes_2025_2026.csv")
    n_all = len(df)
    df = df[df["Latitude"].fillna(0).ne(0) & df["Longitude"].fillna(0).ne(0)].copy()
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["Longitude"], df["Latitude"]), crs="EPSG:4326").to_crs(CRS)
    g["is_bike"] = g["Bicycle_Involved"].eq("Yes")
    g["date"] = pd.to_datetime(g["Crash_Date_and_Time"], utc=True)
    g["year"] = g["date"].dt.year
    g["injury_serious"] = g["Crash_Severity"].str.contains(r"\((?:K|A)\)", regex=True, na=False)
    g = g[["Crash_ID", "date", "year", "Hour_of_Day", "Crash_Type", "Crash_Severity", "is_bike", "injury_serious",
           "Crash_Location", "geometry"]]
    print(f"recent crashes: {n_all} rows, {n_all - len(g)} dropped for missing coordinates")
    return g


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.unlink(missing_ok=True)
    layers = {
        "crashes_recent": clean_recent_crashes(),
        "crashes": clean_crashes(read("crashes_2008_2017")),
        "ramps": clean_ramps(read("sidewalk_ramps")),
        "sidewalks": clean_sidewalks(read("sidewalks")),
        "gaps": clean_gaps(read("sidewalk_gaps")),
    }
    for name, g in layers.items():
        g.to_file(OUT, layer=name, driver="GPKG")
        print(f"{name}: {len(g)} rows -> {OUT.name}")
    pb = layers["crashes"].query("is_pedbike")
    print("ped/bike crashes:", len(pb), "| train:", int((pb.split == 'train').sum()), "test:", int((pb.split == 'test').sum()))
    print("ramp status:", layers["ramps"]["ramp_status"].value_counts().to_dict())
