"""CPU only.  Calibration-only choices (spec.md decisions 5-7).
  choose.py candidates   after `calib` and `greedy`: write the static layer-wise candidates into work/config.json
  choose.py final        after `calib_layer`: fix D, F, I, S; write work/config.json and work/calib_table.json"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
CFG = os.path.join(WORK, "config.json")


def rows(stage):
    r = [torch.load(f, weights_only=False) for f in glob.glob(os.path.join(WORK, stage, "*.pt"))]
    assert len(r) == 64, (stage, len(r))
    return r


def table(rs, key="res"):
    qs = [q for r in rs for q in r["q"] if key in q]
    return {n: {m: float(np.mean([q[key][n][m] for q in qs])) for m in ("em", "f1", "gold", "kl") if m in qs[0][key][n]}
            for n in qs[0][key]}


def best(t, names):
    return max(names, key=lambda n: (t[n]["em"], t[n]["f1"], -t[n]["kl"]))


def main():
    if sys.argv[1] == "candidates":
        lay = table(rows("calib"), "layer")
        sens = sorted(range(32), key=lambda l: -lay[f"L{l}"]["kl"])
        greedy = json.load(open(os.path.join(WORK, "greedy.json")))["order"]
        even = [0, 8, 16, 24, 31, 4, 12, 20, 28]
        cands = dict(greedy=greedy + [l for l in sens if l not in greedy], sens=sens, first=list(range(32)),
                     last=list(range(31, -1, -1)), even=even + [l for l in range(32) if l not in even])
        json.dump(dict(I_candidates=cands), open(CFG, "w"), indent=1)
        print({k: v[:5] for k, v in cands.items()})
        return
    cfg = json.load(open(CFG))
    t = table(rows("calib"))
    t.update(table(rows("calib_layer")))
    d = best(t, [n for n in t if n.startswith("D:")])
    f = best(t, [n for n in t if n.startswith("F:")])
    i = best(t, [n for n in t if n.startswith("I:")])
    s = best(t, ["SR", d, i])
    cfg.update(D=d[2:], F=f[2:], I=i[2:], I_order=cfg["I_candidates"][i[2:]], S="SR" if s == "SR" else s[0])
    json.dump(cfg, open(CFG, "w"), indent=1)
    teach = [q["teacher"] for r in rows("calib") for q in r["q"]]
    t["exact"] = {m: float(np.mean([x[m] for x in teach])) for m in ("em", "f1")}
    json.dump(t, open(os.path.join(WORK, "calib_table.json"), "w"), indent=1)
    for n, v in t.items():
        print(f"{n:22s} " + " ".join(f"{m} {x:.4f}" for m, x in v.items()))
    print({k: cfg[k] for k in ("D", "F", "I", "S")}, cfg["I_order"][:6])


if __name__ == "__main__":
    main()
