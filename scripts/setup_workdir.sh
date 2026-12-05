#!/usr/bin/env bash
# Build the work directory that every script and config in this repository expects.
#
#   SCL_ROOT=~/sclembas_rep bash scripts/setup_workdir.sh
#
# Layout created under $SCL_ROOT (default ~/sclembas_rep), matching the training machines:
#   scLEMBAS/                     upstream clone, pinned at 32d362b (unmodified)
#   kang_runs/nb/                 upstream notebooks/ + Kang_2017 overrides   (Kang runs)
#   kang_runs/data/processed/     Kang inputs from Zenodo 21419937 (downloaded here)
#   work_notebooks/               upstream notebooks/ + McCauley_2024 and Parse_2025 preprocessing scripts
#   data/                         McCauley preprocessing outputs (work_notebooks/McCauley_2024 writes here)
#   mccauley_runs/m5/nb/          upstream notebooks/ + McCauley_2024 run-time overrides (McCauley runs)
#   mccauley_runs/m5/data/processed -> ../../../data/processed
#   data_parse/                   Parse preprocessing outputs (work_notebooks/Parse_2025 writes here)
#   parse_runs/nb/                upstream notebooks/ + Parse_2025 run-time utils (Parse runs)
#   edge_results/                 run outputs (one folder per config)
#
# The configs in configs/paper/ use the ~/sclembas_rep paths. If SCL_ROOT is elsewhere, rewrite them:
#   sed -i "s|~/sclembas_rep|$SCL_ROOT|" configs/paper/*/*.yaml
set -euo pipefail
SCL_ROOT=${SCL_ROOT:-$HOME/sclembas_rep}
REPO=$(cd "$(dirname "$0")/.." && pwd)
PIN=32d362bdba28d2ca68f4d88571e00a09e585cde4
mkdir -p "$SCL_ROOT" && cd "$SCL_ROOT"

if [ ! -d scLEMBAS/.git ]; then
  git clone https://github.com/hmbaghdassarian/scLEMBAS.git
fi
git -C scLEMBAS checkout -q "$PIN"
echo "upstream scLEMBAS at $(git -C scLEMBAS rev-parse HEAD)"

for d in kang_runs/nb work_notebooks mccauley_runs/m5/nb parse_runs/nb; do
  mkdir -p "$d"
  cp -rn scLEMBAS/notebooks/. "$d"/           # upstream notebooks, never overwriting existing files
done
mkdir -p parse_runs/nb/Parse_2025 work_notebooks/Parse_2025/05_Training
cp -r "$REPO"/workdir_overlay/. "$SCL_ROOT"/   # our path-patched and new scripts take precedence

mkdir -p data/raw data/processed data_parse/raw data_parse/processed kang_runs/data/processed kang_runs/results edge_results
mkdir -p mccauley_runs/m5/data
[ -e mccauley_runs/m5/data/processed ] || ln -s ../../../data/processed mccauley_runs/m5/data/processed

# Kang inputs: the scLEMBAS authors' processed files
Z=https://zenodo.org/records/21419937/files
for f in Kang_expr_scored.h5ad Kang_tf_activity.h5ad Kang_sn_ppis.csv Kang_5foldCV_splits.json; do
  [ -s kang_runs/data/processed/$f ] || curl -fL --retry 5 -o kang_runs/data/processed/$f "$Z/$f"
done
echo "work directory ready at $SCL_ROOT"
echo "McCauley raw data: see README (GSE246368 / Zenodo 10602177); Parse raw data: see README."
