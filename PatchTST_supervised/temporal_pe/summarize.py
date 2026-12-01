"""Summarize test MSE and MAE across seeds from the run logs.

Usage (from PatchTST_supervised):
    python temporal_pe/summarize.py logs/TemporalPE/PatchTemporal_ETTh1_336_96_s*.log
"""
import re
import statistics
import sys

RESULT = re.compile(r"mse:([\d.]+), mae:([\d.]+)")

rows = []
for path in sys.argv[1:]:
    with open(path) as f:
        found = RESULT.findall(f.read())
    if not found:
        print(f"{path}: no final result (run unfinished or failed)")
        continue
    mse, mae = map(float, found[-1])
    rows.append((path, mse, mae))
    print(f"{path}\n    MSE {mse:.4f}   MAE {mae:.4f}")

if len(rows) >= 2:
    mses = [r[1] for r in rows]
    maes = [r[2] for r in rows]
    print(f"\nMean over {len(rows)} seeds:  MSE {statistics.mean(mses):.4f} ± {statistics.stdev(mses):.4f}"
          f"   MAE {statistics.mean(maes):.4f} ± {statistics.stdev(maes):.4f}  (± = sample std)")
