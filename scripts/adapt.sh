#!/usr/bin/env bash
# Label-free adaptation of a trained U-Net to new sequences with our loss (experiment G1).
#   scripts/adapt.sh START.pt DATA_ROOT OUT_DIR "seq1 seq2 ..." [--set key=value ...]
# START.pt: {"model": state_dict} of atl's U-Net (ours, or converted MPCM weights). Guo's network is not supported here.
set -euo pipefail
[ $# -ge 4 ] || { sed -n 2,4p "$0"; exit 1; }
START=$(realpath "$1"); DATA=$(realpath "$2"); OUT=$(realpath -m "$3"); SEQS=$(echo $4 | tr ' ' ','); shift 4
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
PYTHONPATH="$ROOT" exec python scripts/train.py --config configs/dsec_ours_full.yaml --set data_root="$DATA" --set out_dir="$OUT" \
  --set init_ckpt="$START" --set "train_seqs=[$SEQS]" --set max_steps=1000 --set epochs=1000 --set accum_steps=1 --set lr=0.00001 \
  --set schedule=constant --set anneal=null --set optimizer=adam --set weight_decay=0 --set val_every=1000000000 \
  --set resume=false "$@"
