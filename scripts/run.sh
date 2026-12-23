#!/usr/bin/env bash
# Full training run.   scripts/run.sh {ours|ats|mpcm} DATA_ROOT OUT_DIR [--set key=value ...]
# NGPU=1|2|4 (default 1). The official protocol has an effective batch of 28 per optimizer step:
#   1 GPU: 14 per step x accum 2      2 GPUs: 14 each x accum 1      4 GPUs: 7 each (BatchNorm then sees 7, not 14)
# Re-running the same command resumes from OUT_DIR/last.pt.
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,6p "$0"; exit 1; }
[ -d "$2" ] || { echo "no such data directory: $2"; exit 1; }
METHOD=$1; DATA=$(realpath "$2"); OUT=$(realpath -m "$3"); shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd); NGPU=${NGPU:-1}
case $METHOD in ours) CFG=dsec_ours_full ;; ats) CFG=dsec_ats_v2_full ;; mpcm) CFG=dsec_mpcm_full ;; *) echo "method: ours, ats or mpcm"; exit 1 ;; esac
case $NGPU in 1) B=14; A=2 ;; 2) B=14; A=1 ;; 4) B=7; A=1 ;; *) echo "NGPU must be 1, 2 or 4"; exit 1 ;; esac
LAUNCH=(python); [ "$NGPU" -gt 1 ] && LAUNCH=(torchrun --standalone --nproc_per_node="$NGPU")
cd "$ROOT"
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" exec "${LAUNCH[@]}" scripts/train.py --config "configs/$CFG.yaml" \
  --set data_root="$DATA" --set out_dir="$OUT" --set batch_size=$B --set accum_steps=$A "$@"
