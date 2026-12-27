#!/usr/bin/env bash
# Predict flow on the public DSEC test set. Upload by hand, once, after settings are frozen.
# Usage: CKPT=network.pt bash run/10_submit.sh
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/test"
: "${CKPT:?set CKPT to the final checkpoint, e.g. CKPT=$OUT/ours/ours_s0/last.pt bash run/10_submit.sh}"
python scripts/tools/dsec_submit.py --ckpt "$CKPT" --test_root "$DATA/test" --timestamps scripts/data/test_timestamps --out "$OUT/submission"
echo "flow maps written: $(find "$OUT/submission" -name '*.png' | wc -l)"
