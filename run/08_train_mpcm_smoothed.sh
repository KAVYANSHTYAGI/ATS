#!/usr/bin/env bash
# CONTROL. The baseline plus 16 px output smoothing; tests our night claim.
# Usage: bash run/08_train_mpcm_smoothed.sh [--set key=value ...]
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/train"
EXTRA=("$@")
one() { LABEL=mpcm_smoothed bash scripts/seeds.sh mpcm "$DATA/train" "$OUT/mpcm_smoothed" "$1" "${TRAIN_SET[@]}" \
          --set flow_pool=16 --set flow_tv=1.0 "${EXTRA[@]}"; }
per_seed one
python scripts/collect_results.py "$OUT/mpcm_smoothed/results.csv"
