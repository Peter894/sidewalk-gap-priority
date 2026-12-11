"""Download context data for the study box: Census block-group boundaries, OpenStreetMap destinations, and
(optionally) ACS 5-year demographics.

Outputs (data/raw/):
  block_groups_2020.geojson   Census TIGERweb block groups intersecting the study box (public, no key)
  osm_pois.geojson            OpenStreetMap destinations in the box (public Overpass service; can be slow, retried)
  acs_block_groups.csv        ACS 5-year estimates by block group (ONLY if env var CENSUS_API_KEY is set;
                              the Census API now requires a free key: https://api.census.gov/data/key_signup.html)

Usage: python scripts/download_context_data.py [boundaries] [osm] [acs]   (default: all that can run)
The API key is read from the environment and never written to disk.
"""
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "cis635-student-project"}
W, S, E, N = -85.695, 42.950, -85.645, 42.985  # same study box as download_data.py

TIGER_BG = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/11/query"
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]

ACS_VARS = {
    "B01003_001E": "pop_total",
    "B25044_001E": "households",
    "B25044_003E": "hh_owner_no_vehicle",
    "B25044_010E": "hh_renter_no_vehicle",
    "B17001_001E": "poverty_universe",
    "B17001_002E": "below_poverty",
    "B01001_001E": "age_universe",
    **{f"B01001_{n:03d}E": f"age65_{n}" for n in (20, 21, 22, 23, 24, 25, 44, 45, 46, 47, 48, 49)},
}


def http_json(url, data=None, timeout=120):
    req = urllib.request.Request(url, data=data, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def boundaries():
    p = {"where": "1=1", "geometry": f"{W},{S},{E},{N}", "geometryType": "esriGeometryEnvelope", "inSR": 4326,
         "spatialRel": "esriSpatialRelIntersects", "outFields": "GEOID,STATE,COUNTY,TRACT,BLKGRP,AREALAND,AREAWATER",
         "outSR": 4326, "f": "geojson"}
    gj = http_json(TIGER_BG + "?" + urllib.parse.urlencode(p))
    (RAW / "block_groups_2020.geojson").write_text(json.dumps(gj))
    print(f"block groups: {len(gj['features'])}")
    return gj


OSM_QUERY = f"""[out:json][timeout:80];
(
  nwr["amenity"~"^(school|college|university|hospital|clinic|doctors|pharmacy|library|community_centre|social_facility|townhall|place_of_worship|bus_station)$"]({S},{W},{N},{E});
  nwr["shop"~"^(supermarket|convenience|grocery)$"]({S},{W},{N},{E});
  nwr["highway"="bus_stop"]({S},{W},{N},{E});
  nwr["public_transport"="platform"]({S},{W},{N},{E});
  nwr["healthcare"]({S},{W},{N},{E});
  nwr["name"~"Grand Valley State|GVSU|Cook-DeVos|Eberhard|Seidman|Keller Engineering",i]({S},{W},{N},{E});
);
out center tags;"""


def osm():
    body = urllib.parse.urlencode({"data": OSM_QUERY}).encode()
    last = None
    for attempt in range(6):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            d = http_json(url, data=body, timeout=150)
            feats = []
            for el in d["elements"]:
                c = el.get("center") or el
                if "lat" not in c:
                    continue
                t = el.get("tags", {})
                kind = t.get("amenity") or t.get("shop") or ("bus_stop" if t.get("highway") == "bus_stop" else None) \
                    or t.get("public_transport") or t.get("healthcare") or "other"
                feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
                              "properties": {"osm_type": el["type"], "osm_id": el["id"], "kind": kind,
                                             "name": t.get("name"), "operator": t.get("operator")}})
            (RAW / "osm_pois.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
            kinds = {}
            for f in feats:
                kinds[f["properties"]["kind"]] = kinds.get(f["properties"]["kind"], 0) + 1
            print(f"osm: {len(feats)} features ->", dict(sorted(kinds.items(), key=lambda kv: -kv[1])))
            return
        except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError) as e:
            last = e
            wait = 5 * (attempt + 1)
            print(f"  overpass attempt {attempt + 1} failed ({type(e).__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Overpass failed after retries: {last}")


def acs(year=2024):
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        print("acs: skipped (set CENSUS_API_KEY; free key at https://api.census.gov/data/key_signup.html)")
        return
    gj = json.loads((RAW / "block_groups_2020.geojson").read_text())
    tracts = sorted({(f["properties"]["COUNTY"], f["properties"]["TRACT"]) for f in gj["features"]})
    rows = []
    for county, tract in tracts:
        q = {"get": "NAME," + ",".join(ACS_VARS), "for": "block group:*", "in": f"state:26 county:{county} tract:{tract}", "key": key}
        data = http_json(f"https://api.census.gov/data/{year}/acs/acs5?" + urllib.parse.urlencode(q))
        head = data[0]
        rows += [dict(zip(head, r)) for r in data[1:]]
    for r in rows:
        r["GEOID"] = r["state"] + r["county"] + r["tract"] + r["block group"]
    names = {**ACS_VARS}
    with open(RAW / "acs_block_groups.csv", "w", newline="") as fh:
        cols = ["GEOID", "NAME", *ACS_VARS]
        w = csv.writer(fh)
        w.writerow(["GEOID", "NAME", *names.values()])
        for r in rows:
            w.writerow([r["GEOID"], r["NAME"], *[r[c] for c in ACS_VARS]])
    print(f"acs {year}: {len(rows)} block groups")


SVI_TRACT = ("https://onemap.cdc.gov/onemapservices/rest/services/SVI/"
             "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/FeatureServer/2/query")
SVI_FIELDS = ["FIPS", "LOCATION", "E_TOTPOP", "E_HH", "E_NOVEH", "EP_NOVEH", "E_POV150", "EP_POV150",
              "E_AGE65", "EP_AGE65", "E_AGE17", "EP_AGE17", "E_DISABL", "EP_DISABL", "EP_MINRTY", "RPL_THEMES"]


def svi():
    """CDC/ATSDR Social Vulnerability Index 2022 (ACS 2018-2022), tract level, public and key-free."""
    p = {"where": "1=1", "geometry": f"{W},{S},{E},{N}", "geometryType": "esriGeometryEnvelope", "inSR": 4326,
         "spatialRel": "esriSpatialRelIntersects", "outFields": ",".join(SVI_FIELDS), "outSR": 4326, "f": "geojson"}
    gj = http_json(SVI_TRACT + "?" + urllib.parse.urlencode(p))
    (RAW / "svi_tracts_2022.geojson").write_text(json.dumps(gj))
    print(f"svi tracts: {len(gj['features'])}")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    steps = sys.argv[1:] or ["boundaries", "osm", "svi", "acs"]
    for s in steps:
        {"boundaries": boundaries, "osm": osm, "acs": acs, "svi": svi}[s]()
