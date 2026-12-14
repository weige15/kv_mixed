"""LOCKED acceptance evaluator (spec.md).  CPU only.
Usage: evaluate.py               read work/test/*.pt + work/config.json, print gates and tables, write work/summary.json
       evaluate.py --selftest    the gate rule on synthetic inputs (must reject a null effect)"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
B_BOOT, N_TEST, NQ = 10000, 512, 4
THRESH = dict(A=5.0, B=2.0, C=2.0, D=2.0)
METRICS = ("em", "f1", "gold", "kl")


def boot(x, seed=0):
    """x: one value per article -> mean, 95% percentile bootstrap interval"""
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (B_BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def verdict(diff_pp, thresh):
    mean, lo, hi = boot(diff_pp)
    v = "PASS" if mean >= thresh and lo > 0 else "FAIL" if hi < thresh else "INCONCLUSIVE"
    return dict(mean=mean, lo=lo, hi=hi, thresh=thresh, verdict=v)


def question_arms(res, teacher):
    """one question -> arm -> metrics; E = mean of the 5 seeds, G = mean of the two other-paragraph donors"""
    out = {n: res[n] for n in ("U4", "U2", "SR", "D", "F", "Fprev", "H", "I")}
    for name, parts in (("E", [f"E{s}" for s in range(5)]), ("G", ["G_diff0", "G_diff1"]), ("G_same", ["G_same0"])):
        out[name] = {m: float(np.mean([res[p][m] for p in parts])) for m in METRICS}
    out["exact"] = dict(em=teacher["em"], f1=teacher["f1"])
    return out


def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.pt")))
    rows = [torch.load(f, weights_only=False) for f in files]
    return rows


def by_article(rows, arm, metric, qfilter=None):
    out = []
    for r in rows:
        v = [question_arms(q["res"], q["teacher"])[arm][metric] for i, q in enumerate(r["q"]) if not qfilter or qfilter(r, i)]
        out.append(np.mean(v) if v else np.nan)
    a = np.array(out)
    return a[~np.isnan(a)]


def gates(rows, S):
    d = lambda a, b: 100 * (by_article(rows, a, "em") - by_article(rows, b, "em"))
    pairs = dict(A=("H", "D"), B=("F", S), C=("F", "G"), D=("H", "F"))
    return {g: dict(pair=f"{a}-{b}", **verdict(d(a, b), THRESH[g])) for g, (a, b) in pairs.items()}


def selftest():
    rng = np.random.default_rng(1)
    null = rng.normal(0, 15, 512)
    null -= null.mean()
    assert verdict(null, 2.0)["verdict"] == "FAIL", "a precise null effect must fail"
    assert verdict(2 * null, 2.0)["verdict"] == "INCONCLUSIVE", "a noisy null must not pass"
    assert verdict(null + 6, 2.0)["verdict"] == "PASS"
    assert verdict(null - 6, 2.0)["verdict"] == "FAIL"
    assert verdict(3 * null + 2.2, 2.0)["verdict"] == "INCONCLUSIVE"  # above threshold, interval includes 0
    noisy = rng.normal(0, 60, 64)
    assert verdict(noisy - noisy.mean() + 1, 2.0)["verdict"] == "INCONCLUSIVE"

    def arm(em):
        return dict(em=em, f1=em, gold=em, kl=0.0)

    def fake(diff):
        names = ["U4", "U2", "SR", "D", "F", "Fprev", "H", "I", "G_diff0", "G_diff1", "G_same0"] + [f"E{s}" for s in range(5)]
        rows = []
        for a in range(512):
            qs = []
            for _ in range(4):
                base = float(rng.random() < 0.5)
                res = {n: arm(base) for n in names}
                if rng.random() < diff:
                    res["F"] = arm(1.0)
                    res["H"] = arm(1.0)
                qs.append(dict(res=res, teacher=dict(em=1.0, f1=1.0)))
            rows.append(dict(q=qs))
        return rows

    same = gates(fake(0.0), "SR")
    assert all(g["verdict"] == "FAIL" for g in same.values()), same
    up = gates(fake(0.3), "SR")
    assert up["A"]["verdict"] == up["B"]["verdict"] == up["C"]["verdict"] == "PASS" and up["D"]["verdict"] == "FAIL", up
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    cfg = json.load(open(os.path.join(WORK, "config.json")))
    rows = load(os.path.join(WORK, "test"))
    assert len(rows) == N_TEST and all(len(r["q"]) == NQ for r in rows), f"incomplete test set: {len(rows)}"
    S = cfg["S"]
    out = dict(config=cfg, n_articles=len(rows), n_questions=len(rows) * NQ, gates=gates(rows, S), arms={}, diffs={})
    arms = ["exact", "U4", "U2", "SR", "D", "E", "F", "Fprev", "G", "G_same", "H", "I"]
    for a in arms:
        ms = ("em", "f1") if a == "exact" else METRICS
        out["arms"][a] = {m: boot(by_article(rows, a, m) * (1 if m == "kl" else 100)) for m in ms}
    for a in arms[2:]:
        u2, u4 = out["arms"]["U2"]["em"][0], out["arms"]["U4"]["em"][0]
        out["arms"][a]["recovered_em"] = (out["arms"][a]["em"][0] - u2) / (u4 - u2)
    for a, b in (("H", "D"), ("F", S), ("F", "G"), ("H", "F"), ("F", "G_same"), ("F", "SR"), ("F", "D"), ("F", "I"), ("F", "E"),
                 ("F", "Fprev"), ("H", S), ("U4", "U2"), ("U4", "H"), ("exact", "U4")):
        ms = ("em", "f1") if a == "exact" else METRICS
        out["diffs"][f"{a}-{b}"] = {m: boot((by_article(rows, a, m) - by_article(rows, b, m)) * (1 if m == "kl" else 100)) for m in ms}
    masked = ["SR", "D", "E0", "F", "Fprev", "G_same0", "G_diff0", "H", "I"]
    out["coverage"] = {n: {k: boot([100 * np.mean([q["mask"][n][k] for q in r["q"]]) for r in rows]) for k in ("ans", "para", "frac")}
                       for n in masked}
    jac = lambda kinds: boot([np.mean([q["jaccard"][k] for q in r["q"] for k in kinds]) for r in rows])
    out["jaccard"] = dict(same=jac(["same0"]), diff=jac(["diff0", "diff1"]))
    json.dump(out, open(os.path.join(WORK, "summary.json"), "w"), indent=1)
    for g, v in out["gates"].items():
        print(f"Gate {g} ({v['pair']} >= {v['thresh']}): {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]  {v['verdict']}")
    print(f"\nstatic comparator S = {S}\n{'arm':8s} {'EM':>22s} {'F1':>7s} {'gold1':>7s} {'KL':>7s} {'recov':>7s}")
    for a, v in out["arms"].items():
        e = v["em"]
        print(f"{a:8s} {e[0]:7.2f} [{e[1]:5.2f},{e[2]:6.2f}] {v['f1'][0]:7.2f} " +
              (f"{v['gold'][0]:7.2f} {v['kl'][0]:7.3f} " if "gold" in v else " " * 16) + f"{100 * v.get('recovered_em', float('nan')):6.1f}%")
    print()
    for k, v in out["diffs"].items():
        print(f"{k:12s} " + "  ".join(f"{m} {x[0]:+.2f} [{x[1]:+.2f},{x[2]:+.2f}]" for m, x in v.items()))
    print()
    for n, v in out["coverage"].items():
        print(f"{n:8s} answer chunk recall {v['ans'][0]:5.1f}%  paragraph {v['para'][0]:5.1f}%  4-bit share of article {v['frac'][0]:.1f}%")
    print("jaccard same / diff", out["jaccard"])


if __name__ == "__main__":
    main()
