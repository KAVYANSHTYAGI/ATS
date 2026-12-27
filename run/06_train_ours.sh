#!/usr/bin/env bash
# MAIN EXPERIMENT. Train our method for every seed, then evaluate day and night.
# Usage: bash run/06_train_ours.sh [--set key=value ...]
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/train"
EXTRA=("$@")
one() { bash scripts/seeds.sh ours "$DATA/train" "$OUT/ours" "$1" "${TRAIN_SET[@]}" "${EXTRA[@]}"; }
per_seed one
python scripts/collect_results.py "$OUT/ours/results.csv"
