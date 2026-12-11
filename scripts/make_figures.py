"""Draw the three report figures from the saved processed data and result tables.

Input : data/processed/cell_features_v2.gpkg, data/processed/study_area.gpkg, config/campus_anchors.csv,
        output/fusion_differences_ci.csv, output/tradeoff.csv
Output: docs/figures/fig1_study_area.png, fig2_fusion_differences.png, fig3_tradeoff.png
Needs matplotlib (see requirements.txt).
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon as MplPolygon

ROOT = Path(__file__).resolve().parent.parent
PROC, OUT, FIG = ROOT / "data" / "processed", ROOT / "output", ROOT / "docs" / "figures"
CRS = "EPSG:32616"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})


def fig1():
    cells = gpd.read_file(PROC / "cell_features_v2.gpkg", layer="cells")
    gaps = gpd.read_file(PROC / "study_area.gpkg", layer="gaps")
    a = pd.read_csv(ROOT / "config" / "campus_anchors.csv")
    a = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.lon, a.lat), crs="EPSG:4326").to_crs(CRS)

    fig, ax = plt.subplots(figsize=(3.45, 3.0), dpi=300)
    patches = [MplPolygon(np.array(g.exterior.coords), closed=True) for g in cells.geometry]
    y = cells["target_test_pedbike"].values
    zero = [p for p, v in zip(patches, y) if v == 0]
    hit = [p for p, v in zip(patches, y) if v > 0]
    ax.add_collection(PatchCollection(zero, facecolor="#f4f4f4", edgecolor="#bdbdbd", linewidth=0.15))
    pc2 = PatchCollection(hit, cmap="Reds", edgecolor="#9a9a9a", linewidth=0.15)
    pc2.set_array(y[y > 0]); pc2.set_clim(0, y.max())
    ax.add_collection(pc2)
    for g in gaps.geometry:
        for part in getattr(g, "geoms", [g]):
            xs, ys = part.xy
            ax.plot(xs, ys, color="#1f5aa0", lw=1.1, solid_capstyle="round")
    for _, r in a.iterrows():
        ax.add_patch(Circle((r.geometry.x, r.geometry.y), 800, fill=False, ls="--", lw=0.6, ec="#12303a"))
        ax.plot(r.geometry.x, r.geometry.y, "o", ms=3.5, color="#12303a")
        ax.annotate("Pew" if "Pew" in r["name"] else "Health", (r.geometry.x, r.geometry.y), xytext=(4, 4), textcoords="offset points", fontsize=7)
    b = cells.total_bounds
    ax.set_xlim(b[0], b[2]); ax.set_ylim(b[1], b[3]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(pc2, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("ped/bike crashes 2015-17 per cell", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.plot([], [], color="#1f5aa0", lw=1.1, label="city-flagged gaps (51)")
    ax.plot([], [], ls="--", color="#12303a", lw=0.6, label="800 m from campus")
    ax.legend(loc="lower left", fontsize=6, frameon=True, framealpha=0.9)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig1_study_area.png"); plt.close(fig)


def fig2():
    d = pd.read_csv(OUT / "fusion_differences_ci.csv")
    d = d[d["comparison"].str.startswith("ALL")]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), dpi=300, sharey=True)
    sizes = sorted(d["hex_size_m"].unique())
    for ax, m, title in zip(axes, ("spearman", "capture10"), ("rank correlation", "share in top 10%")):
        s = d[d["metric"] == m].set_index("hex_size_m").loc[sizes]
        ypos = np.arange(len(sizes))[::-1]
        ax.hlines(ypos, s["ci_low"], s["ci_high"], color="#444", lw=1.0)
        ax.plot(s["mean_diff"], ypos, "o", ms=3, color="#b8452e")
        ax.axvline(0, color="#12303a", lw=0.7, ls="--")
        ax.set_title(title, fontsize=7.5)
        ax.set_yticks(ypos); ax.set_yticklabels([f"{x} m" for x in sizes])
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("fused minus crash history only", fontsize=6.5)
    axes[0].set_ylabel("hexagon size", fontsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "fig2_fusion_differences.png"); plt.close(fig)


def fig3():
    t = pd.read_csv(OUT / "tradeoff.csv")
    fig, ax = plt.subplots(figsize=(3.45, 2.1), dpi=300)
    ax.plot(t.risk_weight, t.crash_capture, "-o", ms=2.5, color="#b8452e", label="2015-17 crashes in top 10% of cells")
    ax.plot(t.risk_weight, t.gap_share_top20, "-s", ms=2.5, color="#1f5aa0", label="city gap length in top 20% of cells")
    ax.plot(t.risk_weight, t.bad_ramp_share_top20, "-^", ms=2.5, color="#e0a030", label="bad ramps in top 20% of cells")
    ax.set_xlabel("weight on crash risk", fontsize=7); ax.set_ylabel("share captured", fontsize=7)
    ax.set_ylim(0, 0.8); ax.tick_params(labelsize=6.5); ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "fig3_tradeoff.png"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig1(); fig2(); fig3()
    print("figures ->", FIG)
