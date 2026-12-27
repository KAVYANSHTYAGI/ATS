#!/usr/bin/env bash
# A few training steps and a small evaluation for both methods. Its numbers mean nothing.
# Usage: bash run/04_smoke.sh
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/train"
for m in ours mpcm; do
  o="$OUT/smoke_$(date +%H%M%S)/$m"
  NGPU=1 bash scripts/run.sh $m "$DATA/train" "$o" --set batch_size=2 --set accum_steps=1 --set max_steps=10 \
      --set log_every=5 --set max_val_windows=20 --set num_workers=4 --set resume=false
  python scripts/evaluate.py --ckpt "$o/last.pt" --data "$DATA/train" --max-windows 20
done
