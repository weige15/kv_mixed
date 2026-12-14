"""results/summary.json -> results/paired.csv (every pairwise difference, article bootstrap 95 % CI)."""
import csv
import json
import os

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
S = json.load(open(os.path.join(RES, "summary.json")))
with open(os.path.join(RES, "paired.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["comparison", "view", "metric", "diff", "ci_low", "ci_high"])
    for name, d in S["diffs"].items():
        for view, e in d.items():
            for k, x in e.items():
                w.writerow([name, view, k, *(round(v, 6) for v in x)])
