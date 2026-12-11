#!/usr/bin/env bash
# Re-run every evaluation behind the paper's tables from the processed data in data/processed/.
# Writes output/*.csv and docs/figures/*.png. Takes a few minutes (the hexagon-size sensitivity run is the slow part).
# Usage (from the repository root, with the virtual environment active):  bash scripts/reproduce_results.sh
set -euo pipefail
cd "$(dirname "$0")"          # scripts/ (some scripts import each other)
for s in baseline_eval fusion_test fusion_forward forward_check tradeoff sensitivity_hex_size make_figures; do
  echo "=== $s"
  python "$s.py"
done
