"""Markdown table (mean and spread over seeds) from the csv files written by scripts/evaluate.py --csv.

    python scripts/collect_results.py runs/*/results.csv
"""
import csv
import statistics as st
import sys
from collections import defaultdict

rows = defaultdict(dict)                      # (method, split) -> seed -> row; a repeated seed keeps the latest
for path in sys.argv[1:]:
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["method"], r["split"]][r["seed"]] = r
print("| method | split | seeds | windows | EPE | AE | 3PE % |\n|---|---|---|---|---|---|---|")
for (m, s), by_seed in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    v = list(by_seed.values())
    def cell(k):
        x = [float(r[k]) for r in v]
        return f"{st.mean(x):.3f}" + (f" ± {st.stdev(x):.3f}" if len(x) > 1 else "")
    print(f"| {m} | {s} | {len(v)} | {v[0]['windows']} | {cell('EPE')} | {cell('AE')} | {cell('3PE')} |")
