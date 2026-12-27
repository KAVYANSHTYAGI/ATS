#!/usr/bin/env bash
# Train and evaluate one method over several seeds, one csv row per seed and split.
#   scripts/seeds.sh {ours|ats|mpcm} DATA_ROOT OUT_ROOT "0 1 2" [--set key=value ...]
# NIGHT sequences (flow labels, outside the 24 training sequences) are evaluated as a second split.
set -euo pipefail
[ $# -ge 4 ] || { sed -n 2,5p "$0"; exit 1; }
METHOD=$1; DATA=$2; OUT=$3; SEEDS=$4; shift 4; ROOT=$(cd "$(dirname "$0")/.." && pwd)
NIGHT=${NIGHT:-"zurich_city_09_a zurich_city_10_a zurich_city_10_b"}; CSV=$OUT/results.csv; mkdir -p "$OUT"
for s in $SEEDS; do
  o=$OUT/${METHOD}_s$s
  "$ROOT/scripts/run.sh" "$METHOD" "$DATA" "$o" --set seed="$s" "$@"
  E=(python "$ROOT/scripts/evaluate.py" --ckpt "$o/last.pt" --data "$DATA" --csv "$CSV" --method "${LABEL:-$METHOD}" --seed "$s")
  PYTHONPATH="$ROOT" "${E[@]}" --split val
  PYTHONPATH="$ROOT" "${E[@]}" --split night --seqs $NIGHT --max-windows 300
done
python "$ROOT/scripts/collect_results.py" "$CSV"
