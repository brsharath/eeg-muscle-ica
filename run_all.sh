#!/usr/bin/env bash
# Reproduce every number and figure in the project from scratch.
# Usage:  ./run_all.sh          (about 2-3 minutes after the first download)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install -e .
fi
PY=.venv/bin/python

$PY -m pytest -q
$PY scripts/00_download_data.py
$PY scripts/01_toy_cocktail_party.py
$PY scripts/02_semisynthetic_validation.py
$PY scripts/03_real_eeg.py
$PY scripts/04_build_dashboard.py
echo "Done. Figures in figures/, numbers in results/, dashboard in dashboard/index.html."
