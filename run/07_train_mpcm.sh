#!/usr/bin/env bash
# BASELINE. Train the MotionPriorCMax loss with its official settings, same data and seeds.
# Usage: bash run/07_train_mpcm.sh [--set key=value ...]
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/train"
EXTRA=("$@")
one() { bash scripts/seeds.sh mpcm "$DATA/train" "$OUT/mpcm" "$1" "${TRAIN_SET[@]}" "${EXTRA[@]}"; }
per_seed one
python scripts/collect_results.py "$OUT/mpcm/results.csv"
