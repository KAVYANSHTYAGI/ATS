#!/usr/bin/env bash
# Measure seconds per step and GPU memory on this machine, before the long runs.
# Usage: bash run/05_time_it.sh
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/train"
time_one() { # label  method  extra --set
  local o="$OUT/timing_$(date +%H%M%S)/$1" m=$2; shift 2
  bash scripts/run.sh "$m" "$DATA/train" "$o" "${TRAIN_SET[@]}" --set max_steps=${TIMING_STEPS:-30} \
      --set log_every=5 --set max_val_windows=4 --set resume=false "$@"
  python - "$o/log.jsonl" "$BATCH" "$ACCUM" <<'PY'
import json, sys
r = [d for d in map(json.loads, open(sys.argv[1])) if "sec" in d]
s = (r[-1]["sec"] - r[0]["sec"]) / (r[-1]["step"] - r[0]["step"])
n = 14317 // int(sys.argv[2]) // int(sys.argv[3]) * 100          # optimiser steps in 100 epochs
print(f"RESULT: {s:.2f} s/step, peak GPU memory {r[-1].get('mem_gb', 0):.1f} GB, "
      f"full run ({n} steps) about {s * n / 3600:.0f} hours per seed, training only")
PY
}
echo "--- ours, start of training (wide kernel, slowest)"; time_one ours_start ours --set anneal=null --set loss.h=4.0
echo "--- ours, after the first 30% (narrow kernel)";      time_one ours_end ours --set anneal=null --set loss.h=1.0
echo "--- mpcm";                                          time_one mpcm mpcm
