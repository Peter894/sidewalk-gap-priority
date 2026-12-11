"""Download City of Grand Rapids layers clipped to the GVSU downtown + health campus study box.

Source: City of Grand Rapids open data (ArcGIS REST services). Layers are queried read-only and
saved as GeoJSON (WGS84) in data/raw/. Re-run to refresh. Standard library only.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

# Study box (lon/lat, WGS84): should cover GVSU Pew Campus and the Michigan St health campus.
BBOX = (-85.695, 42.950, -85.645, 42.985)

CITY_MAP = "https://maps.grcity.us/arcgis/rest/services/ArcGIS_Online/ENG_CGR_Sidewalks/MapServer"
CITY_FEAT = "https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services"

LAYERS = {
    "sidewalk_gaps": f"{CITY_MAP}/1",
    "sidewalk_ramps": f"{CITY_MAP}/0",
    "sidewalks": f"{CITY_FEAT}/CGR_Sidewalks/FeatureServer/0",
    "crashes_2008_2017": f"{CITY_FEAT}/CGRCrashData/FeatureServer/0",
}

OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
PAGE = 500  # stay under every layer's maxRecordCount


def get(url, params):
    full = url + "/query?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": "cis635-student-project"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def fetch_layer(url):
    base = {
        "where": "1=1",
        "geometry": ",".join(map(str, BBOX)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "outSR": 4326,
        "f": "geojson",
    }
    expected = get(url, {**base, "returnCountOnly": "true", "f": "json"})["count"]
    feats, offset = [], 0
    while True:
        page = get(url, {**base, "resultOffset": offset, "resultRecordCount": PAGE})
        got = page.get("features", [])
        feats += got
        if not got or len(got) < PAGE and not page.get("exceededTransferLimit"):
            break
        offset += len(got)
        time.sleep(0.3)
    return feats, expected


# Tables (no geometry): citywide, kept whole; they carry Latitude/Longitude columns and are clipped later.
# GRPD "Traffic Crashes": Jan 2025 - present, updated by the police hub. No pedestrian flag; 'Bicycle_Involved' only.
TABLES = {
    "traffic_crashes_2025_2026": f"{CITY_FEAT}/Traffic_Crashes/FeatureServer/0",
}


def fetch_table(url):
    base = {"where": "1=1", "outFields": "*", "f": "json"}
    expected = get(url, {**base, "returnCountOnly": "true"})["count"]
    rows, offset = [], 0
    while True:
        page = get(url, {**base, "resultOffset": offset, "resultRecordCount": PAGE, "orderByFields": "ObjectID"})
        got = [f["attributes"] for f in page.get("features", [])]
        rows += got
        if not got:
            break
        offset += len(got)
        time.sleep(0.3)
    return rows, expected


if __name__ == "__main__":
    import csv
    import sys
    from datetime import datetime, timezone

    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or [*LAYERS, *TABLES]  # optionally name layers/tables to refresh, e.g. sidewalk_gaps
    for name in wanted:
        if name in TABLES:
            rows, expected = fetch_table(TABLES[name])
            for r in rows:  # ArcGIS dates are epoch milliseconds
                for k, v in r.items():
                    if k.endswith("Date_and_Time") and v:
                        r[k] = datetime.fromtimestamp(v / 1000, timezone.utc).isoformat()
            path = OUT / f"{name}.csv"
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            flag = "" if len(rows) == expected else f"  <-- MISMATCH (expected {expected})"
            print(f"{name}: {len(rows)} rows, {path.stat().st_size / 1e6:.1f} MB{flag}")
            continue
        url = LAYERS[name]
        feats, expected = fetch_layer(url)
        path = OUT / f"{name}.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        flag = "" if len(feats) == expected else f"  <-- MISMATCH (expected {expected})"
        print(f"{name}: {len(feats)} features, {path.stat().st_size / 1e6:.1f} MB{flag}")
