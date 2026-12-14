"""Robustness checks on the low-budget result (CPU).  Writes results/checks.json and results/fig_budget.csv."""
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FRACS = (0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
load = lambda d: [torch.load(os.path.join(d, f"{i}.pt"), weights_only=False) for i in range(512)]
x = load(os.path.join(HERE, "work", "xtest"))
test = load(os.path.join(ROOT, "work", "test"))


def ci(a, seed=0):
    a = np.asarray(a, float)
    idx = np.random.default_rng(seed).integers(0, len(a), (10000, len(a)))
    lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
    return [round(float(a.mean()), 3), round(float(lo), 3), round(float(hi), 3)]


def per_art(res, name, metric="em", rows=range(512)):
    return np.array([100 * np.mean([q[res][name][metric] for q in x[a]["q"]]) for a in rows])


out = {}
subsets = dict(all512=range(512), first128_hypothesis=range(128), fresh384=range(128, 512))
for rep, res in (("rep1", "res"), ("rep2", "res2")):
    for sn, rows in subsets.items():
        e = {}
        for f in FRACS:
            F = per_art(res, f"F@{f}", rows=rows)
            e[str(f)] = {"F_em": round(float(F.mean()), 2), "SR_em": round(float(per_art(res, f"SR@{f}", rows=rows).mean()), 2),
                         "F-SR": ci(F - per_art(res, f"SR@{f}", rows=rows)),
                         "F-I": ci(F - per_art(res, f"I@{f}", rows=rows)),
                         "F-E0": ci(F - per_art(res, f"E0@{f}", rows=rows))}
        out[f"{rep}:{sn}"] = e
# attention at low budget against attention at 15 %, averaged over the two noise realisations
both = lambda n: (per_art("res", n) + per_art("res2", n)) / 2
out["F_low_minus_F15_both_reps"] = {str(f): ci(both(f"F@{f}") - both("F@0.15")) for f in FRACS}
out["F_minus_SR_both_reps"] = {str(f): ci(both(f"F@{f}") - both(f"SR@{f}")) for f in FRACS}
u4 = (np.array([100 * np.mean([q["res"]["U4"]["em"] for q in test[a]["q"]]) for a in range(512)]) + per_art("res2", "U4")) / 2
out["U4_both_reps"] = ci(u4)
out["F_minus_U4_both_reps"] = {str(f): ci(both(f"F@{f}") - u4) for f in FRACS}
# where the 4-bit tokens go: answer-chunk coverage and first / last chunk
cov = {}
for f in FRACS:
    ans, first, last = [], [], []
    for a in range(512):
        for qi, q in enumerate(x[a]["q"]):
            s = q["share"][f"F@{f}"].float()
            t = test[a]["q"][qi]["ans_tok"]
            ans.append(np.mean([float(s[i // 32]) for i in t]))
            first.append(float(s[0]))
            last.append(float(s[-1]))
    cov[str(f)] = dict(answer=round(100 * float(np.mean(ans)), 1), first_chunk=round(100 * float(np.mean(first)), 1),
                       last_chunk=round(100 * float(np.mean(last)), 1))
out["F_coverage"] = cov
json.dump(out, open(os.path.join(HERE, "results", "checks.json"), "w"), indent=1)
for k, v in out.items():
    print(k)
    if isinstance(v, dict):
        for a, b in v.items():
            print("  ", a, b)
    else:
        print("  ", v)
