"""Sidewalk-gap priority explorer: GVSU downtown (Pew) campus and Michigan St health campus, Grand Rapids.

Run:  streamlit run app/streamlit_app.py
Reads precomputed files from data/processed and output/ (build them with the scripts in scripts/).
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROC, OUT = ROOT / "data" / "processed", ROOT / "output"
BASEMAP = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
COMPONENTS = {"risk": "Crash risk", "need": "Infrastructure need", "equity": "Equity", "exposure_v2": "Exposure"}
DEFAULT_W = {"risk": 0.40, "need": 0.20, "equity": 0.15, "exposure_v2": 0.25}

st.set_page_config(page_title="Sidewalk gap priority explorer", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading data...")
def load():
    cells = gpd.read_file(PROC / "cell_features_v2.gpkg", layer="cells")
    gaps = gpd.read_file(PROC / "study_area.gpkg", layer="gaps")
    crashes = gpd.read_file(PROC / "study_area.gpkg", layer="crashes")
    ramps = gpd.read_file(PROC / "study_area.gpkg", layer="ramps")
    try:
        recent = gpd.read_file(PROC / "study_area.gpkg", layer="crashes_recent")
        recent = recent[recent["is_bike"].astype(bool)]
    except Exception:
        recent = None
    anchors = pd.read_csv(ROOT / "config" / "campus_anchors.csv")

    ll = lambda g: g.to_crs(4326)
    cells_ll = ll(cells)
    base = pd.DataFrame(cells.drop(columns="geometry"))
    base["coords"] = [[list(p) for p in g.exterior.coords] for g in cells_ll.geometry]

    # gap <-> cell overlap table (static): used to score each gap by the cells it crosses
    ov = gpd.overlay(gaps[["OBJECTID", "geometry"]], cells[["cell_id", "geometry"]], how="intersection", keep_geom_type=True)
    ov["len"] = ov.geometry.length
    gap_cells = pd.DataFrame(ov[["OBJECTID", "cell_id", "len"]])

    gaps_ll = ll(gaps)
    paths = []
    for _, r in gaps_ll.iterrows():
        geoms = getattr(r.geometry, "geoms", [r.geometry])
        for g in geoms:
            paths.append({"OBJECTID": r["OBJECTID"], "street": r["street"], "city_score": r["city_score"],
                          "path": [list(p) for p in g.coords]})
    pb = ll(crashes[crashes["is_pedbike"]])
    bad = ll(ramps[ramps["ramp_status"].isin(["noncompliant", "no_ramp"])])
    return {
        "cells": base, "gaps": pd.DataFrame(gaps.drop(columns="geometry")), "gap_cells": gap_cells,
        "gap_paths": pd.DataFrame(paths),
        "pedbike": pd.DataFrame({"lon": pb.geometry.x, "lat": pb.geometry.y, "year": pb["YEAR"], "kind": np.where(pb["is_ped"], "pedestrian", "bicycle")}),
        "recent": None if recent is None else pd.DataFrame({"lon": ll(recent).geometry.x, "lat": ll(recent).geometry.y}),
        "ramps": pd.DataFrame({"lon": bad.geometry.x, "lat": bad.geometry.y}),
        "anchors": anchors,
    }


def read_csv(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else None


def to_color(v):
    """0..1 -> pale yellow to deep red, RGBA."""
    v = float(np.clip(v, 0, 1))
    lo, hi = np.array([255, 245, 200]), np.array([178, 24, 43])
    rgb = lo + (hi - lo) * v
    return [int(rgb[0]), int(rgb[1]), int(rgb[2]), 190]


D = load()
cells = D["cells"].copy()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Priority blend")
mode = st.sidebar.radio(
    "Score to show",
    ["Blend of all sources", "Crash risk only", "Infrastructure need only", "Equity only", "Exposure only"],
    help="Switch between the fused blend and each single source to see what fusion changes.",
)
st.sidebar.caption("Blend weights (normalized to sum to 1)")
w_in = {k: st.sidebar.slider(label, 0.0, 1.0, DEFAULT_W[k], 0.05, key=f"w_{k}", disabled=(mode != "Blend of all sources"))
        for k, label in COMPONENTS.items()}
single = {"Crash risk only": "risk", "Infrastructure need only": "need", "Equity only": "equity", "Exposure only": "exposure_v2"}
if mode == "Blend of all sources":
    tot = sum(w_in.values()) or 1.0
    W = {k: v / tot for k, v in w_in.items()}
else:
    W = {k: (1.0 if k == single[mode] else 0.0) for k in COMPONENTS}
st.sidebar.caption("Effective weights: " + "  |  ".join(f"{COMPONENTS[k]} {v:.0%}" for k, v in W.items()))

focus = st.sidebar.selectbox("Focus area", ["Whole study box", "Within 800 m of a campus", "Pew to health campus corridor (straight line)"])
top_n = st.sidebar.slider("Cells to list", 5, 30, 15)
st.sidebar.markdown("**Map layers**")
show_cells = st.sidebar.checkbox("Priority hexagons", True)
show_gaps = st.sidebar.checkbox("City-flagged sidewalk gaps", True)
show_ramps = st.sidebar.checkbox("Non-compliant or missing ramps", False)
show_crash = st.sidebar.checkbox("Pedestrian and bike crashes 2008-2017", False)
show_recent = st.sidebar.checkbox("Bicycle crashes 2025-2026", False, disabled=D["recent"] is None)

cells["priority"] = sum(W[k] * cells[k] for k in COMPONENTS)
mask = pd.Series(True, index=cells.index)
if focus.startswith("Within"):
    mask = cells["near_campus"].astype(bool)
elif focus.startswith("Pew"):
    mask = cells["on_campus_corridor"].astype(bool)
cells["in_focus"] = mask
lo, hi = cells["priority"].min(), cells["priority"].max()
cells["color"] = [to_color((p - lo) / (hi - lo + 1e-9)) if m else [200, 200, 200, 40] for p, m in zip(cells["priority"], cells["in_focus"])]
cells["priority_txt"] = cells["priority"].round(2).astype(str)
for k in COMPONENTS:
    cells[f"{k}_txt"] = cells[k].round(2).astype(str)

# ---------------------------------------------------------------- header
st.title("Sidewalk gap priority explorer")
st.caption("GVSU downtown (Pew) campus and Michigan St health campus, Grand Rapids. Fuses city sidewalk, ramp and crash layers with "
           "Census/CDC demographics and OpenStreetMap destinations. A decision-support prototype for a class project, not an official ranking.")

tab_map, tab_gaps, tab_evidence, tab_about = st.tabs(["Map and ranking", "Audit city gap list", "Evidence", "About and limits"])

# ---------------------------------------------------------------- tab 1
with tab_map:
    layers = []
    if show_cells:
        layers.append(pdk.Layer("PolygonLayer", cells, get_polygon="coords", get_fill_color="color", get_line_color=[90, 90, 90, 90],
                                line_width_min_pixels=1, pickable=True, auto_highlight=True))
    if show_gaps:
        layers.append(pdk.Layer("PathLayer", D["gap_paths"], get_path="path", get_color=[20, 90, 160, 255], width_min_pixels=4, pickable=True))
    if show_ramps:
        layers.append(pdk.Layer("ScatterplotLayer", D["ramps"], get_position=["lon", "lat"], get_radius=7, get_fill_color=[240, 160, 30, 200]))
    if show_crash:
        pb = D["pedbike"].assign(color=D["pedbike"]["kind"].map({"pedestrian": [20, 20, 20, 190], "bicycle": [120, 60, 160, 190]}))
        layers.append(pdk.Layer("ScatterplotLayer", pb, get_position=["lon", "lat"], get_radius=9, get_fill_color="color"))
    if show_recent and D["recent"] is not None:
        layers.append(pdk.Layer("ScatterplotLayer", D["recent"], get_position=["lon", "lat"], get_radius=10, get_fill_color=[0, 150, 120, 220]))
    a = D["anchors"]
    layers.append(pdk.Layer("ScatterplotLayer", a, get_position=["lon", "lat"], get_radius=800, stroked=True, filled=False,
                            get_line_color=[18, 48, 58, 200], line_width_min_pixels=2))
    layers.append(pdk.Layer("ScatterplotLayer", a, get_position=["lon", "lat"], get_radius=40, get_fill_color=[18, 48, 58, 255]))
    view = pdk.ViewState(latitude=float(a["lat"].mean()), longitude=float(a["lon"].mean()), zoom=13.1)
    tip = {"html": "<b>Cell {cell_id}</b><br/>Priority {priority_txt}<br/>Risk {risk_txt} | Need {need_txt}<br/>Equity {equity_txt} | Exposure {exposure_v2_txt}<br/>"
                   "Ped/bike crashes 2008-14: {pedbike_train}<br/>Bad ramps: {ramps_bad} | Gap length (m): {gap_len_m}"}
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=BASEMAP, tooltip=tip), height=560)
    st.caption("Darker red = higher priority under the weights at left. The two circles mark the campuses, 800 m radius (about a 10-minute walk). "
               "Hexagons are about 150 m across. Basemap: CARTO, (c) OpenStreetMap contributors.")

    ranked = cells[cells["in_focus"]].sort_values("priority", ascending=False).head(top_n).copy()
    ranked["main driver"] = ranked[list(COMPONENTS)].mul(pd.Series(W)).idxmax(axis=1).map(COMPONENTS)
    show = ranked[["cell_id", "priority", "main driver", "risk", "need", "equity", "exposure_v2", "pedbike_train", "ramps_bad", "gap_len_m", "dist_campus_m"]]
    show = show.rename(columns={"exposure_v2": "exposure", "pedbike_train": "ped/bike crashes 2008-14", "ramps_bad": "bad ramps",
                                "gap_len_m": "city gap length (m)", "dist_campus_m": "distance to campus (m)"}).round(2)
    st.subheader(f"Top {len(show)} cells in the selected focus area")
    st.dataframe(show, hide_index=True, width="stretch")
    st.download_button("Download this ranking (CSV)", show.to_csv(index=False), "top_cells.csv", "text/csv")

    # fusion vs single source: how much does the blend change the top 10%?
    k = max(int(round(len(cells) * 0.10)), 1)
    t_now = set(cells.nlargest(k, "priority")["cell_id"])
    t_risk = set(cells.nlargest(k, "risk")["cell_id"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Top-10% cells shared with crash-history-only", f"{len(t_now & t_risk)} of {k}")
    held = cells["target_test_pedbike"].sum()
    c2.metric("2015-17 ped/bike crashes inside the top 10%", f"{cells.set_index('cell_id').loc[list(t_now), 'target_test_pedbike'].sum() / held:.0%}")
    c3.metric("Cells above 800 m from any campus", f"{int((~cells['near_campus'].astype(bool)).sum())} of {len(cells)}")

    st.markdown("**Explain one cell**")
    pick = st.selectbox("Cell", list(ranked["cell_id"]) or list(cells["cell_id"]))
    row = cells.set_index("cell_id").loc[pick]
    e1, e2 = st.columns([1, 1])
    e1.bar_chart(pd.DataFrame({"component score (0-1)": [row[k] for k in COMPONENTS]}, index=list(COMPONENTS.values())))
    e2.write({
        "Ped/bike crashes 2008-14": int(row["pedbike_train"]),
        "Non-compliant or missing ramps": int(row["ramps_bad"]),
        "City-flagged gap length (m)": round(float(row["gap_len_m"]), 0),
        "Sidewalk density (km per km2)": round(float(row["sidewalk_density_km_km2"]), 1),
        "Households with no vehicle": f"{row['nov_share']:.0%}",
        "Age 65+": f"{row['age65_share']:.0%}",
        "Destinations within 400 m": int(row["dest_total_400"]),
        "Distance to nearest campus (m)": round(float(row["dist_campus_m"]), 0),
    })

# ---------------------------------------------------------------- tab 2
with tab_gaps:
    st.subheader("How does the city's own gap score compare?")
    st.write("Each of the city's flagged gaps is scored by the cells it crosses (length-weighted average of the cell priority under the "
             "weights at left), then compared with the city's rubric score. Large rank differences show where the two views disagree.")
    gc = D["gap_cells"].merge(cells[["cell_id", "priority"]], on="cell_id")
    ours = gc.groupby("OBJECTID").apply(lambda d: np.average(d["priority"], weights=d["len"]), include_groups=False).rename("our_score")
    g = D["gaps"].merge(ours, on="OBJECTID", how="left")
    g["our_rank"] = g["our_score"].rank(ascending=False, method="min")
    g["city_rank"] = g["city_score"].rank(ascending=False, method="min")
    g["rank_difference"] = g["city_rank"] - g["our_rank"]
    ok = g.dropna(subset=["our_score", "city_score"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Gaps compared", len(ok))
    c2.metric("Rank agreement (Spearman)", f"{ok['our_score'].rank().corr(ok['city_score'].rank()):+.2f}")
    c3.metric("Distinct city scores", int(ok["city_score"].nunique()))
    st.caption("Most gaps share nearly the same city score, so the city rubric separates them weakly. Gaps are few (51 in the study box), "
               "so treat ranks as a conversation starter, not a verdict.")
    table = ok[["street", "city_score", "city_rank", "our_score", "our_rank", "rank_difference", "neighborhood_of_focus", "length_m"]].copy()
    table["our_score"] = table["our_score"].round(3)
    table["length_m"] = table["length_m"].round(0)
    st.dataframe(table.sort_values("our_rank"), hide_index=True, width="stretch")
    st.caption("rank_difference > 0: our blend ranks the gap higher than the city's rubric does.")

# ---------------------------------------------------------------- tab 3
with tab_evidence:
    st.subheader("Does fusing sources help?")
    st.write("Spatially blocked, repeated cross-validation on 908 hexagonal cells (about 150 m across). Target: pedestrian and bicycle crashes in 2015-2017 "
             "(held out). Crash-history features use 2008-2014 only.")
    r = read_csv("fusion_test_results.csv")
    if r is not None:
        st.dataframe(r[["feature_set", "n_features", "spearman_mean", "capture10_mean", "deviance_mean"]].rename(
            columns={"spearman_mean": "rank correlation", "capture10_mean": "share of crashes in top 10% of cells", "deviance_mean": "Poisson deviance (lower=better)"}),
            hide_index=True, width="stretch")
    st.write("**Reading it:** crash history alone predicts later crashes about as well as everything fused. The other sources recover "
             "roughly 70% of its rank signal without any crash history, mostly through destinations. Fusion matters most where crash "
             "records are thin, not where they are rich.")

    s, d = read_csv("sensitivity_hex_size.csv"), read_csv("fusion_differences_ci.csv")
    if s is not None and d is not None:
        st.markdown("**Is this robust? Hexagon size and confidence intervals**")
        st.write("The same test repeated at five hexagon sizes (85 m, the main size, to 400 m). Intervals are 95% from a block bootstrap, which resamples whole spatial "
                 "blocks so neighboring cells stay together. Rank correlation is shown, with its interval in brackets.")
        s = s.assign(cell=s.apply(lambda r: f"{r.spearman:.2f} ({r.spearman_ci_low:.2f} to {r.spearman_ci_high:.2f})", axis=1))
        piv = s.pivot(index="feature_set", columns="hex_size_m", values="cell")
        cells_at = s.groupby("hex_size_m")["n_cells"].first()
        piv.columns = [f"{c} m ({cells_at[c]} cells)" for c in piv.columns]
        order = [o for o in ("crash history only", "destinations only", "fused, no crash history", "ALL sources fused") if o in piv.index]
        st.dataframe(piv.reindex(order), width="stretch")
        dd = d.assign(
            **{"hex size (m)": d["hex_size_m"], "metric": d["metric"].map({"spearman": "rank correlation", "capture10": "share in top 10%"}),
               "difference (95% interval)": d.apply(lambda r: f"{r.mean_diff:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f})", axis=1),
               "clearly different from zero?": d["ci_excludes_zero"].map({True: "yes", False: "no"})})
        st.dataframe(dd[["hex size (m)", "comparison", "metric", "difference (95% interval)", "clearly different from zero?"]],
                     hide_index=True, width="stretch")
        st.caption("Fusing everything is never clearly better than crash history alone, at any size. Without crash history, fused features are clearly "
                   "worse on rank correlation at every size. Few spatial blocks at 300 m (16) and 400 m (11) make those intervals less "
                   "trustworthy, and an interval can sit slightly off-center from the averaged figure beside it. 85 m (about 150 m across) is the main size, chosen for "
                   "neighborhood-scale detail. At this size most cells have no crash at all, so the top-10% capture figures are noisier.")

    f = read_csv("fusion_forward_results.csv")
    if f is not None:
        st.markdown("**Forward check on recent bicycle crashes (2025-2026)**")
        st.dataframe(f[["feature_set", "spearman_mean", "capture10_mean"]].rename(columns={"spearman_mean": "rank correlation", "capture10_mean": "share in top 10%"}),
                     hide_index=True, width="stretch")
        st.caption("The recent crash table has no pedestrian flag, so this check is bicycles only.")
    t = read_csv("tradeoff.csv")
    if t is not None:
        st.subheader("Trade-off as the weight on crash risk changes")
        st.line_chart(t.set_index("risk_weight")[["crash_capture", "gap_share_top20", "bad_ramp_share_top20"]].rename(columns={
            "crash_capture": "share of 2015-17 crashes in top 10% of cells", "gap_share_top20": "share of city gap length in top 20% of cells",
            "bad_ramp_share_top20": "share of bad ramps in top 20% of cells"}))
        st.caption("More weight on crash risk finds crashes better but covers fewer flagged gaps. Crash hotspots and the city's flagged gaps are mostly in different places.")

# ---------------------------------------------------------------- tab 4
with tab_about:
    st.markdown("""
**What the four scores mean (each 0 to 1 per hexagon, higher = higher priority)**
- **Crash risk:** pedestrian and bicycle crashes 2008-2014 (log-scaled, injury crashes weighted more).
- **Infrastructure need:** city-flagged gap length, non-compliant or missing ramps, and thin sidewalk coverage.
- **Equity:** households with no vehicle, age 65+, disability and poverty.
- **Exposure:** destinations within 400 m (schools, health, food, transit, civic), population density, and closeness to the two campuses.

**Limits you should know**
- Crash data ends in 2017 (City of Grand Rapids layer). The sidewalk layer's inspections run 2014 to 2017, but the ramp and gap layers are live snapshots (ramp inspection dates run into 2026), so some infrastructure features postdate the 2015-17 test years. A recent police table covers 2025-26 but has bicycles only.
- Reported crashes are not the same as danger: places few people walk show few crashes.
- Census counts are spread over hexagons by area, which is crude near the river, rail and freeways. Block-group figures have margins of error. Poverty and disability are tract-level.
- OpenStreetMap coverage of destinations is uneven. Campus locations come from OpenStreetMap points.
- The corridor option is a straight line between the campuses, not a real walking route.
- The blend weights are a judgement. The Evidence tab shows what each choice costs.
- 908 cells but only 270 held-out crashes (144 cells with one) is a small sample; differences between close scores are within noise. The Evidence tab repeats the test at five hexagon sizes with confidence intervals.

**Data sources**
City of Grand Rapids open data (sidewalks, ramps, gaps, crashes 2008-2017); Grand Rapids Police Department traffic crashes (2025-2026); US Census Bureau ACS 2020-2024 5-year (block group) and TIGERweb boundaries;
CDC/ATSDR Social Vulnerability Index 2022; (c) OpenStreetMap contributors (ODbL); CARTO basemap.
Method inspired by FlexiReg (Sun et al., KDD '25): score small hexagonal cells, then roll up to larger regions.
""")
