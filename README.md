# Sidewalk gap priority explorer

A decision-support prototype and a small study for ranking sidewalk gaps near Grand Valley State University's Pew Campus (downtown Grand Rapids) and Health Campus (Michigan Street). It fuses eight public datasets on a hexagonal grid and asks whether the added sources predict later pedestrian and bicycle crashes better than crash history alone.

Course project for CIS 635 Knowledge Discovery and Data Mining, Fall 2026. Author: Eric Peterson.

- **Paper:** [docs/paper.pdf](docs/paper.pdf) (source: [docs/paper.md](docs/paper.md), Word version: [docs/paper.docx](docs/paper.docx))
- **Demo:** a Streamlit app, `app/streamlit_app.py` (see Quick start)

## What I found

On 908 hexagonal cells (85 m center to vertex, about 147 m flat to flat), with crash history from 2008 to 2014 and a held-out target of 270 pedestrian and bicycle crashes from 2015 to 2017:

| Feature set | Spearman (95% interval) | Share of held-out crashes in top 10% of cells |
|---|---|---|
| Crash history only | 0.446 (0.384 to 0.499) | 0.646 |
| All five sources fused | 0.455 (0.399 to 0.504) | 0.646 |
| Fused minus crash history only | +0.010 (-0.006 to +0.027) | -0.002 (-0.031 to +0.027) |

Fusion did not clearly beat crash history, at this grid size or at four larger ones. Without crash history, the other sources still carry about 70 to 75 percent of the rank signal. Read the limitations in the paper before using any number here: the context features postdate the test years, the sample is small (270 crashes in 144 cells), and the test shows retrospective alignment, not a forecast.

## Quick start (run the demo)

The repository includes a processed data snapshot, so the app and every evaluation run without downloading anything.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Tested with Python 3.14 (geopandas 1.2, scikit-learn 1.9, streamlit 1.67). Other recent Python versions are untested.

## Reproduce the paper's tables

```bash
bash scripts/reproduce_results.sh     # reruns every evaluation, a few minutes
pytest -q                             # checks the saved tables against the numbers in the paper
```

| Paper table or figure | Script | Output |
|---|---|---|
| Table 3 and Table 6, Figure 2 (Run B, intervals, five grid sizes) | `scripts/sensitivity_hex_size.py` | `output/sensitivity_hex_size.csv`, `output/fusion_differences_ci.csv` |
| Table 4 (Run A, 800 m blocks) | `scripts/fusion_test.py` | `output/fusion_test_results.csv`, `output/fusion_test_paired.csv` |
| Table 5 (fixed scoring rules) | `scripts/baseline_eval.py` | `output/baseline_results.csv` |
| Section 5.4 (recent bicycle crashes) | `scripts/fusion_forward.py`, `scripts/forward_check.py` | `output/fusion_forward_results.csv`, `output/forward_check_results.csv` |
| Section 5.5 and Figure 3 (trade-off) | `scripts/tradeoff.py` | `output/tradeoff.csv` |
| Figures 1 to 3 | `scripts/make_figures.py` | `docs/figures/*.png` |

All random choices use fixed seeds. A rerun on the included snapshot reproduces every table in `output/` exactly. (`output/baseline_results.csv` was regenerated for this repository because an earlier copy had been written on a different grid size. `output/reproduction_run.log` is the log of that rerun.)

## Rebuild the data from the source services

Only needed if you want fresh pulls. Results will change: the recent police table keeps growing, OpenStreetMap changes, and the city layers are live.

```bash
python scripts/download_data.py                 # City of Grand Rapids layers and GRPD crash table, into data/raw/
python scripts/download_context_data.py         # Census boundaries, CDC SVI, OpenStreetMap, ACS
python scripts/clean_data.py                    # data/processed/study_area.gpkg
python scripts/build_grid_and_map.py            # hexagonal grid
python scripts/build_features.py                # crash, infrastructure and campus features
python scripts/build_context_features.py        # people and destination features
```

The ACS step needs a free Census API key in the environment (`export CENSUS_API_KEY=...`). The key is read from the environment and never written to disk. Without it the ACS step is skipped and `data/raw/acs_block_groups.csv` from this repository is used.

## Repository layout

```
app/        Streamlit app (map, ranking, audit of the city gap list, evidence, limits)
config/     campus anchor points
data/raw/   small context files (Census, CDC, OpenStreetMap); city downloads are not included
data/processed/   cleaned layers, hexagonal grid and per-cell features (the snapshot the results come from)
scripts/    download, clean, feature building, evaluations, figures
output/     result tables written by the evaluation scripts
docs/       paper (Markdown, Word, PDF), figures, and the script that builds the Word file
tests/      checks that the saved tables match the paper
```

## Data

| Dataset | Publisher | Period | Notes |
|---|---|---|---|
| Crashes 2008 to 2017, sidewalk gaps, sidewalks, curb ramps | City of Grand Rapids, Engineering (open data services) | see paper, Table 1 | clipped to the study box and cleaned in `data/processed/study_area.gpkg` |
| Traffic Crashes 2025 to 2026 | Grand Rapids Police Department | 2025 to 2026 | bicycle flag only, no pedestrian flag |
| ACS 5-year estimates, TIGERweb boundaries | U.S. Census Bureau | 2020 to 2024 | public domain |
| Social Vulnerability Index 2022 | CDC/ATSDR | ACS 2018 to 2022 | public domain |
| Points of interest | OpenStreetMap contributors | snapshot, November 2026 | Open Database License; attribution required |

The data keep their publishers' terms. I have not independently confirmed the redistribution terms for the City of Grand Rapids and Grand Rapids Police Department data included in `data/processed/`. Check each publisher's terms before reusing them.

## Limits

This is a class project, not an official ranking. Reported crashes are not the same as danger, the context layers are not dated to the test years, and the blend weights are my judgment. The paper's Section 6 lists nine limitations in full.

## License

Code: MIT (see `LICENSE`). Data: see above.
