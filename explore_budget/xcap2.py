"""Capacity at equal quality, per rotation seed and seed-averaged; budget curves.  CPU.  Writes results/capacity_seeds.json"""
import csv, json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FR = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0]
S = json.load(open(os.path.join(HERE, "results", "summary.json")))
D = defaultdict(lambda: np.zeros((512, len(FR))))
for r in csv.DictReader(open(os.path.join(HERE, "results", "per_sample.csv"))):
    for k in ("em", "f1"):
        D[r["method"], int(r["rep"]), k][int(r["article"]), FR.index(float(r["budget"]))] += 100 * float(r[k]) / 4
mib = np.array([S["per_budget"][str(f)]["F"]["mib"] for f in FR])
idx = np.random.default_rng(0).integers(0, 512, (10000, 512))
boot = lambda v: np.concatenate([v.mean(0, keepdims=True), v[idx].mean(1)])


def reach(curve, t):
    out = np.full(len(curve), np.nan)
    for i in range(len(FR) - 1, -1, -1):
        hit = curve[:, i] >= t - 1e-9
        if i == 0:
            out[hit] = mib[0]
            continue
        d = curve[:, i] - curve[:, i - 1]
        w = np.clip(np.where(curve[:, i - 1] >= t - 1e-9, 0, (t - curve[:, i - 1]) / np.where(d == 0, 1, d)), 0, 1)
        out[hit] = (mib[i - 1] + w * (mib[i] - mib[i - 1]))[hit]
    return out


res = {}
for seed in ("seed1", "seed2", "mean"):
    for k in ("em", "f1"):
        c = {}
        for m in ("F", "SR", "I"):
            v = D[m, 1, k] if seed == "seed1" else D[m, 2, k] if seed == "seed2" else (D[m, 1, k] + D[m, 2, k]) / 2
            c[m] = boot(v)
        u4 = c["SR"][:, -1]
        for tn, t in (("static15", c["SR"][:, FR.index(0.15)]), ("u4-1", u4 - 1), ("u4-2", u4 - 2)):
            got = {m: reach(c[m], t) for m in c}
            e = dict(target=round(float(t[0]), 2), mib={m: round(float(got[m][0]), 1) for m in c},
                     frac_of_resamples_F_needs_100pct=round(float((got["F"][1:] > 100).mean()), 3))
            d = got["SR"] - got["F"]
            e["saving_F_vs_SR_mib"] = [round(float(d[0]), 1), *(round(float(y), 1) for y in np.nanpercentile(d[1:], [2.5, 97.5]))]
            res[f"{seed} {k}:{tn}"] = e
json.dump(res, open(os.path.join(HERE, "results", "capacity_seeds.json"), "w"), indent=1)
for a, b in res.items():
    print(a, b)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
x = [100 * f for f in FR]
for a, rep in zip(ax, (1, 2)):
    for m, lab, col in (("F", "Attention", "#257de0"), ("SR", "Sink+Recent", "#f47230"), ("I", "Static layer-wise", "#00b894"), ("E0", "Random", "#999999")):
        a.plot(range(len(FR)), D[m, rep, "em"].mean(0), marker="o", ms=4, color=col, label=lab)
    a.set_xticks(range(len(FR)), [f"{v:g}" for v in x])
    a.set_title(f"rotation seed {rep}" + (" (registered runs)" if rep == 1 else " (exploratory)"), loc="left")
    a.set_xlabel("4-bit share of prompt, % (not to scale)")
    a.grid(axis="y", color="#e6e6e6")
ax[0].set_ylabel("Exact Match, %")
ax[0].legend(frameon=False)
fig.savefig(os.path.join(HERE, "results", "fig_budget_seeds.png"), dpi=150, bbox_inches="tight")
