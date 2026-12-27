#!/usr/bin/env bash
# Adapt a trained network to unlabelled night recordings with our loss; evaluate before and after.
# Usage: START=network.pt bash run/09_adapt.sh [--set key=value ...]
source "$(dirname "$0")/common.sh"
# START: our checkpoint, or MPCM's official weights converted with scripts/tools/convert_mpcm_checkpoint.py
activate
need_dir "$DATA/train"
: "${START:?set START to a checkpoint, e.g. START=$OUT/ours/ours_s0/last.pt bash run/09_adapt.sh}"
START=$(realpath "$START"); CSV="$OUT/adapt/results.csv"; mkdir -p "$OUT/adapt"
EXTRA=("$@")
score() { # checkpoint  label  seed
  python scripts/evaluate.py --ckpt "$1" --data "$DATA/train" --csv "$CSV" --method "$2" --seed "$3" --split val
  python scripts/evaluate.py --ckpt "$1" --data "$DATA/train" --csv "$CSV" --method "$2" --seed "$3" --split night \
      --seqs zurich_city_09_a zurich_city_10_a zurich_city_10_b --max-windows 300; }
one() { local o="$OUT/adapt/s$1"
  bash scripts/adapt.sh "$START" "$DATA/train" "$o" "zurich_city_09_b zurich_city_09_c zurich_city_09_d zurich_city_09_e" \
      --set seed=$1 --set batch_size=$BATCH --set num_workers=$WORKERS "${EXTRA[@]}"
  score "$o/last.pt" after "$1"; }
score "$START" before -
per_seed one
python scripts/collect_results.py "$CSV"
