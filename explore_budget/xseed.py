"""Rotation-seed dependence, from the already saved runs (CPU).  Writes results/seed_check.json."""
import json
import os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
x = [torch.load(os.path.join(HERE, "work", "xtest", f"{i}.pt"), weights_only=False) for i in range(512)]
test = [torch.load(os.path.join(HERE, "..", "work", "test", f"{i}.pt"), weights_only=False) for i in range(512)]
idx = np.random.default_rng(0).integers(0, 512, (10000, 512))


def per_art(res, n, m):
    src = test if res == "res" and n in ("U4", "U2") else x
    return np.array([np.mean([q[res][n][m] for q in r["q"]]) for r in src])


def ci(a):
    lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
    return [round(float(a.mean()), 3), round(float(lo), 3), round(float(hi), 3)]


out = {}
for n in ("U4", "U2", "SR@0.15", "F@0.15", "I@0.15", "E0@0.15"):
    a, b = per_art("res", n, "em"), per_art("res2", n, "em")
    out[n] = dict(em_seed1=round(100 * a.mean(), 2), em_seed2=round(100 * b.mean(), 2), seed2_minus_seed1=ci(100 * (b - a)),
                  f1=[round(100 * float(per_art(r, n, "f1").mean()), 2) for r in ("res", "res2")],
                  kl=[round(float(per_art(r, n, "kl").mean()), 3) for r in ("res", "res2")])
for name, p, q in (("F-SR@15", "F@0.15", "SR@0.15"), ("F-I@15", "F@0.15", "I@0.15"), ("U4-U2", "U4", "U2")):
    for r, s in (("res", "seed1"), ("res2", "seed2")):
        out[f"{name} {s}"] = {m: ci(100 * (per_art(r, p, m) - per_art(r, q, m))) for m in ("em", "f1")}
json.dump(out, open(os.path.join(HERE, "results", "seed_check.json"), "w"), indent=1)
for k, v in out.items():
    print(k, v)
