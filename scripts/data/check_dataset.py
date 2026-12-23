"""Check a DSEC train folder before spending GPU time: every file present and readable.

    python scripts/data/check_dataset.py DATA_ROOT/train --config configs/dsec_ats_v2_full.yaml
"""
import argparse
import sys
from pathlib import Path

from atl.data.dsec import TRAIN_SEQS, VAL_SEQS, DSECSequence
from atl.train.trainer import TrainConfig

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", required=True)
a = ap.parse_args()
cfg = TrainConfig.from_yaml(a.config)
bad, totals = [], {}
for split, seqs, mode in (("train", cfg.train_seqs or TRAIN_SEQS, "images"), ("val", cfg.val_seqs or VAL_SEQS, "gt")):
    totals[split] = 0
    for name in seqs:
        try:
            s = DSECSequence(Path(a.root) / name, windows=mode)
            item = s[len(s) // 2]                                  # reads events, rectify map (and flow for val)
            assert item["t"].size > 0, "empty window"
            totals[split] += len(s)
        except Exception as e:
            bad.append(f"{split} {name}: {e!r}")
    print(f"{split}: {len(seqs)} sequences, {totals[split]} windows")
print("\n".join(bad) if bad else "OK")
sys.exit(1 if bad else 0)
