#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "== 1/5 generating dataset =="
python3 src/generate_dataset.py

echo "== 2/5 Part A: baseline =="
python3 src/baseline_train.py

echo "== 3/5 Part B: robustness exploration =="
python3 src/partB_robustness.py

echo "== 4/5 EDA figures =="
python3 src/eda.py

echo "== 5/5 rendering write-up PDF =="
python3 src/make_writeup_pdf.py

echo "Done. See results/ and figures/."
