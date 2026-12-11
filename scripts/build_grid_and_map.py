"""Build the hexagonal grid over the study box and draw an HTML map to confirm both campuses are covered.

Input : data/processed/study_area.gpkg, config/campus_anchors.csv
Output: data/processed/grid.gpkg (layer hex_<size>m), output/study_area_map.html

Hexagons follow the FlexiReg idea (Sun et al., KDD '25): score small cells first, roll up to larger regions later.
"""
import math
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon, box

ROOT = Path(__file__).resolve().parent.parent
GPKG = ROOT / "data" / "processed" / "study_area.gpkg"
GRID_OUT = ROOT / "data" / "processed" / "grid.gpkg"
MAP_OUT = ROOT / "output" / "study_area_map.html"
CRS = "EPSG:32616"
BBOX_LONLAT = (-85.695, 42.950, -85.645, 42.985)  # same box as download_data.py
HEX_SIZE_M = 85  # center-to-vertex; cell width ~ 147 m (flat to flat), area ~ 0.019 km^2
WALK_RADIUS_M = 800  # about a 10-minute walk


def hex_grid(bounds, size):
    minx, miny, maxx, maxy = bounds
    dx, dy = math.sqrt(3) * size, 1.5 * size
    cells, r = [], 0
    y = miny - size
    while y < maxy + size:
        x = minx - dx + (dx / 2 if r % 2 else 0)
        while x < maxx + dx:
            cells.append(Polygon([(x + size * math.cos(math.radians(60 * k + 30)),
                                   y + size * math.sin(math.radians(60 * k + 30))) for k in range(6)]))
            x += dx
        y += dy
        r += 1
    return cells


def count_in(grid, pts, col):
    j = gpd.sjoin(pts[["geometry"]], grid[["cell_id", "geometry"]], predicate="within")
    grid[col] = grid["cell_id"].map(j.groupby("cell_id").size()).fillna(0).astype(int)


if __name__ == "__main__":
    crashes = gpd.read_file(GPKG, layer="crashes")
    ramps = gpd.read_file(GPKG, layer="ramps")
    gaps = gpd.read_file(GPKG, layer="gaps")
    sidewalks = gpd.read_file(GPKG, layer="sidewalks")

    study = gpd.GeoSeries([box(*BBOX_LONLAT)], crs="EPSG:4326").to_crs(CRS).iloc[0]
    grid = gpd.GeoDataFrame({"geometry": hex_grid(study.bounds, HEX_SIZE_M)}, crs=CRS)
    grid = grid[grid.intersects(study)].reset_index(drop=True)
    grid["cell_id"] = grid.index

    count_in(grid, crashes[crashes.is_pedbike], "pedbike_crashes")
    count_in(grid, crashes[crashes.is_pedbike & (crashes.split == "train")], "pedbike_train")
    count_in(grid, crashes[crashes.is_pedbike & (crashes.split == "test")], "pedbike_test")
    count_in(grid, ramps[ramps.ramp_status == "noncompliant"], "ramps_noncompliant")
    gap_mid = gaps.copy()
    gap_mid["geometry"] = gap_mid.geometry.interpolate(0.5, normalized=True)
    count_in(grid, gap_mid, "gaps")
    grid.to_file(GRID_OUT, layer=f"hex_{HEX_SIZE_M}m", driver="GPKG")

    anchors = pd.read_csv(ROOT / "config" / "campus_anchors.csv")
    anchors_g = gpd.GeoDataFrame(anchors, geometry=gpd.points_from_xy(anchors.lon, anchors.lat), crs="EPSG:4326")

    n = len(grid)
    print(f"hex cells: {n} (size {HEX_SIZE_M} m) | cells with >=1 ped/bike crash: {(grid.pedbike_crashes > 0).sum()} "
          f"({(grid.pedbike_crashes > 0).mean():.0%}) | max per cell: {grid.pedbike_crashes.max()}")
    print(f"cells with >=1 train crash: {(grid.pedbike_train > 0).sum()}, test crash: {(grid.pedbike_test > 0).sum()}")
    print(f"crashes outside any cell: {int(crashes.is_pedbike.sum() - grid.pedbike_crashes.sum())}")

    # ---- map ----
    ll = lambda g: g.to_crs("EPSG:4326")
    m = folium.Map(location=[(BBOX_LONLAT[1] + BBOX_LONLAT[3]) / 2, (BBOX_LONLAT[0] + BBOX_LONLAT[2]) / 2],
                   zoom_start=14, tiles="OpenStreetMap")
    folium.Rectangle([[BBOX_LONLAT[1], BBOX_LONLAT[0]], [BBOX_LONLAT[3], BBOX_LONLAT[2]]],
                     color="#12303A", weight=3, fill=False, tooltip="Study box").add_to(m)

    gh = ll(grid)
    vmax = max(int(grid.pedbike_crashes.max()), 1)

    def hex_style(f):
        v = f["properties"]["pedbike_crashes"]
        return {"fillColor": "#B8452E", "color": "#6B7C85", "weight": 0.6, "fillOpacity": 0 if v == 0 else 0.15 + 0.6 * v / vmax}

    folium.GeoJson(gh[["cell_id", "pedbike_crashes", "pedbike_train", "pedbike_test", "gaps", "ramps_noncompliant", "geometry"]],
                   name=f"Hex grid ({HEX_SIZE_M} m), shaded by ped/bike crashes", style_function=hex_style,
                   tooltip=folium.GeoJsonTooltip(["cell_id", "pedbike_crashes", "pedbike_train", "pedbike_test", "gaps", "ramps_noncompliant"])).add_to(m)
    folium.GeoJson(ll(gaps)[["street", "city_score", "status", "geometry"]], name="Sidewalk gaps (city)",
                   style_function=lambda f: {"color": "#1F7A8C", "weight": 5},
                   tooltip=folium.GeoJsonTooltip(["street", "city_score", "status"])).add_to(m)
    nc = ll(ramps[ramps.ramp_status.isin(["noncompliant", "no_ramp"])])
    fg = folium.FeatureGroup(name="Non-compliant / missing ramps", show=False)
    for _, r in nc.iterrows():
        folium.CircleMarker([r.geometry.y, r.geometry.x], radius=2, color="#F2A33A", fill=True, weight=1).add_to(fg)
    fg.add_to(m)
    for _, a in anchors_g.iterrows():
        folium.Marker([a.lat, a.lon], tooltip=a["name"], icon=folium.Icon(color="darkblue", icon="graduation-cap", prefix="fa")).add_to(m)
        folium.Circle([a.lat, a.lon], radius=WALK_RADIUS_M, color="#12303A", weight=1, fill=False, dash_array="6",
                      tooltip=f"{WALK_RADIUS_M} m (about 10-min walk)").add_to(m)
    folium.LayerControl().add_to(m)
    MAP_OUT.parent.mkdir(exist_ok=True)
    m.save(MAP_OUT)
    print("map ->", MAP_OUT)
