"""CPU only, before any confirmation inference.  Title correlation of the paired differences on the OLD test set
(dynamic_refinement results, 2 seeds) and the CI width / power it implies for the articles in manifest.csv.
Writes results/power.json."""
import json
import math
import os

import numpy as np
import pandas as pd
import torch

import build_data as B

HERE, ROOT = B.HERE, B.ROOT
train, _ = B.read("train")
titles = sorted({t for t, _ in train.values()})
B.random.Random(2026).shuffle(titles)
calib_titles = set(titles[:len(titles) // 6])
old = B.build(train, [c for c, (t, _) in train.items() if t not in calib_titles], 12, 512)
title_of = [train[a["questions"][qi]["context"]][0] for a in old for qi in (0, 2)]  # pair = (article, question paragraph)

p = pd.read_csv(os.path.join(ROOT, "dynamic_refinement", "results", "per_sample_test.csv"))
p["pair"] = p.article * 2 + p.question // 2
g = p.groupby(["method", "seed", "pair"])[["em", "f1"]].mean() * 100
man = pd.read_csv(os.path.join(HERE, "manifest.csv"))
man = man[man.question_index % 2 == 0]
out = {}
phi = lambda z: 0.5 * (1 + math.erf(z / 2 ** 0.5))
for name, a, b in (("D-A", "D", "A"), ("C-A", "C", "A"), ("D-Dyn", "D", "Dyn"), ("D-U4", "D", "U4")):
    for m in ("em", "f1"):
        d = np.stack([(g.loc[a, s][m] - g.loc[b, s][m]).to_numpy() for s in (4242, 777)])
        within = ((d[0] - d[1]) ** 2).mean() / 2
        x = d.mean(0)
        var3 = x.var(ddof=1) - within / 2 + within / 3
        t = pd.DataFrame(dict(x=x, t=title_of)).groupby("t").x
        n, mean = t.size().to_numpy(), t.mean().to_numpy()
        k, N = len(n), len(x)
        msb = (n * (mean - x.mean()) ** 2).sum() / (k - 1)
        msw = ((x - t.transform("mean").to_numpy()) ** 2).sum() / (N - k)
        n0 = (N - (n ** 2).sum() / N) / (k - 1)
        rho_t = max((msb - msw) / (msb + (n0 - 1) * msw), 0.0)
        pairs = x.reshape(-1, 2) - x.mean()
        rho_a = float((pairs[:, 0] * pairs[:, 1]).mean() / x.var())
        r = dict(rho_title=float(rho_t), rho_article=rho_a, sets={})
        se2, w = {}, {}
        for src in ("validation", "train_unused", "combined"):
            if src != "combined":
                c = man[man.source == src].title.value_counts().to_numpy()
                M = c.sum()
                deff = 1 + ((c ** 2).sum() / M - 1) * rho_t + max(rho_a, 0)
                se2[src], w[src], naive = var3 / M * deff, M, var3 / M * (1 + max(rho_a, 0))
                info = dict(pairs=int(M), titles=len(c), design_effect_title=float(se2[src] / naive))
            else:
                se2[src] = sum(se2[s] * (w[s] / sum(w.values())) ** 2 for s in w)
                info = dict(pairs=int(sum(w.values())))
            se = math.sqrt(se2[src])
            r["sets"][src] = dict(info, ci_half_width=1.96 * se, power_2pt=phi(2 / se - 1.96))
        out[f"{name} {m}"] = r
json.dump(out, open(os.path.join(HERE, "results", "power.json"), "w"), indent=1)
for k, v in out.items():
    print(f"{k:9s} rho_t {v['rho_title']:.3f} rho_a {v['rho_article']:+.3f}", " | ".join(
        f"{s} ±{x['ci_half_width']:.2f} power {x['power_2pt']:.2f}" + (f" deff {x['design_effect_title']:.2f}" if 'design_effect_title' in x else "")
        for s, x in v["sets"].items()))
