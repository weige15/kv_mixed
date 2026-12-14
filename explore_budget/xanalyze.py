"""Exploratory analysis (PLAN.md).  CPU.  Writes results/summary.json, results/per_sample.csv, results/allocations.npz and
prints the tables.  Usage: xanalyze.py"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from data import MODEL_PATH  # noqa: E402
from export import kv_bytes  # noqa: E402

OUT = os.path.join(HERE, "results")
FRACS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0)
INNER = FRACS[1:-1]
METHODS = ("F", "SR", "D", "I", "E0", "Fsel", "Psel", "Isel", "Sbest")
MEANS = (0.05, 0.10, 0.15, 0.20, 0.30)
NB = 10000


def load(*p):
    fs = glob.glob(os.path.join(*p, "*.pt"))
    return [torch.load(os.path.join(*p, f"{i}.pt"), weights_only=False) for i in range(len(fs))]


test = load(ROOT, "work", "test")
sweep = load(ROOT, "work", "sweep")
x = load(HERE, "work", "xtest")
cal = load(HERE, "work", "xcalib")
assert len(test) == len(x) == 512 and len(cal) == 64
cfg = json.load(open(os.path.join(ROOT, "work", "config.json")))
sel = json.load(open(os.path.join(HERE, "selection.json")))
NA = len(x)
rng = np.random.default_rng(0)
IDX = rng.integers(0, NA, (NB, NA))


def ci(a):
    """one value per article -> [mean, lo, hi]"""
    a = np.asarray(a, float)
    lo, hi = np.percentile(a[IDX].mean(1), [2.5, 97.5])
    return [float(a.mean()), float(lo), float(hi)]


# ------------------------------------------------------------------------------- arrays (article, question, budget)
def key(m, f, rep):
    if f in (0.0, 1.0):
        return "U2" if f == 0.0 else "U4"
    if m != "Sbest":
        return f"{m}@{f}"
    s = sel["budgets"][str(f)]["S"]
    return f"{'SR' if s == 'SR' else 'Psel' if s.startswith('P:') else 'Isel'}@{f}"


def rec(a, q, m, f, rep):
    if rep == 2:
        return x[a]["q"][q]["res2"][key(m, f, rep)]
    if f in (0.0, 1.0):
        return test[a]["q"][q]["res"][key(m, f, rep)]
    return x[a]["q"][q]["res"][key(m, f, rep)]


V = {}
for rep, ms in ((1, METHODS), (2, ("F", "SR", "I", "E0"))):
    for m in ms:
        for k in ("em", "f1", "kl"):
            V[rep, m, k] = np.array([[[rec(a, q, m, f, rep)[k] for f in FRACS] for q in range(4)] for a in range(NA)], float)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
NTOK = {}


def ntok(t):
    if t not in NTOK:
        NTOK[t] = len(tok(t, add_special_tokens=False)["input_ids"]) + 1
    return NTOK[t]


def bytes_of(a, q, m, f, gen):
    na, lq = x[a]["na"], x[a]["q"][q]["lq"]
    if f in (0.0, 1.0):
        return kv_bytes(na, 0, lq, gen, "u2" if f == 0.0 else "u4")
    k = key(m, f, 1)
    b = x[a]["B"][f]
    kind = "layer" if k.startswith(("I@", "Isel@")) else "mixed"
    extra = 0
    if m in ("Fsel",) and sel["budgets"][str(f)]["F"].endswith("token"):
        extra = na / 8 - np.ceil(na / 32) / 8  # token-level selection needs a per-token map
    return kv_bytes(na, b, lq, gen, kind) + extra


MIB = 2 ** 20
BYTES = {m: np.array([[[bytes_of(a, q, m, f, ntok(rec(a, q, m, f, 1)["pred"])) for f in FRACS] for q in range(4)]
                      for a in range(NA)]) / MIB for m in METHODS}
COST = {m: np.array([[[bytes_of(a, q, m, f, 0) for f in FRACS] for q in range(4)] for a in range(NA)]) / MIB
        for m in METHODS}  # prompt only: what is known when the budget is chosen
art = lambda v: v.mean(1)  # -> (article, budget)
S = {}

# ------------------------------------------------------------------------------- reproduction checks
chk = {}
for m, f_ in [(m, 0.15) for m in ("F", "SR", "D", "I", "E0")]:
    same = [x[a]["q"][q]["res"][f"{m}@{f_}"]["pred"] == test[a]["q"][q]["res"][m]["pred"] for a in range(NA) for q in range(4)]
    chk[f"{m}@15 vs main run"] = float(np.mean(same))
for m in ("F", "SR", "D", "I", "E0"):
    same = [x[a]["q"][q]["res"][f"{m}@{f}"]["pred"] == sweep[a]["q"][q]["res"][f"{m}@{f}"]["pred"]
            for a in range(len(sweep)) for q in range(4) for f in (0.05, 0.10, 0.25, 0.40)]
    chk[f"{m} vs locked sweep"] = float(np.mean(same))
S["reproduction_share_identical_predictions"] = chk
g = lambda r: np.array([np.mean([100 * (r(a, q, "F") - (r(a, q, "G0") + r(a, q, "G1")) / 2) for q in range(4)]) for a in range(NA)])
S["gate_c_check"] = dict(
    main_run=ci(g(lambda a, q, n: test[a]["q"][q]["res"]["F" if n == "F" else f"G_diff{n[1]}"]["em"])),
    full_batches=ci(g(lambda a, q, n: x[a]["q"][q]["res"]["F@0.15" if n == "F" else f"Gchk{n[1]}@0.15"]["em"])))

# ------------------------------------------------------------------------------- 1. per budget
S["per_budget"] = {}
for i, f in enumerate(FRACS):
    e = {}
    for m in METHODS:
        e[m] = dict(em=ci(100 * art(V[1, m, "em"])[:, i]), f1=ci(100 * art(V[1, m, "f1"])[:, i]),
                    kl=ci(art(V[1, m, "kl"])[:, i]), mib=float(BYTES[m][:, :, i].mean()))
    for a, b in (("F", "SR"), ("F", "D"), ("F", "I"), ("F", "Sbest"), ("F", "E0"), ("Fsel", "Sbest")):
        e[f"{a}-{b}"] = {k: ci((1 if k == "kl" else 100) * (art(V[1, a, k])[:, i] - art(V[1, b, k])[:, i]))
                         for k in ("em", "f1", "kl")}
    j = FRACS.index(0.15)
    e["adv_vs_15"] = {b: {k: ci(100 * ((art(V[1, "F", k]) - art(V[1, b, k]))[:, i] - (art(V[1, "F", k]) - art(V[1, b, k]))[:, j]))
                          for k in ("em", "f1")} for b in ("SR", "Sbest")}
    e["rep_flip_rate_F"] = float(100 * np.mean(V[1, "F", "em"][:, :, i] != V[2, "F", "em"][:, :, i]))
    S["per_budget"][str(f)] = e


# ------------------------------------------------------------------------------- 2. capacity at equal quality
def first_reach(curve, cost, target):
    """curve, cost: (n, budgets); target (n,) -> (cost, fraction) of the first linear-interpolated crossing, nan if never"""
    c_out, f_out = np.full(len(curve), np.nan), np.full(len(curve), np.nan)
    fr = np.array(FRACS)
    for i in range(len(FRACS) - 1, -1, -1):
        hit = curve[:, i] >= target - 1e-9
        if i == 0:
            w = np.ones(len(curve))
        else:
            d = curve[:, i] - curve[:, i - 1]
            w = np.where(curve[:, i - 1] >= target - 1e-9, 0, (target - curve[:, i - 1]) / np.where(d == 0, 1, d))
            w = np.clip(w, 0, 1)
        j = max(i - 1, 0)
        c_out[hit] = (cost[:, j] + w * (cost[:, i] - cost[:, j]))[hit]
        f_out[hit] = (fr[j] + w * (fr[i] - fr[j]))[hit]
    return c_out, f_out


S["capacity"] = {}
boot_curve = lambda v: np.concatenate([v.mean(0, keepdims=True), v[IDX].mean(1)])  # row 0 = point estimate
curves = {(m, k): boot_curve(100 * art(V[1, m, k])) for m in METHODS for k in ("em", "f1")}
costs = {m: boot_curve(art(BYTES[m])) for m in METHODS}
for k in ("em", "f1"):
    targets = {"static15": curves["SR", k][:, FRACS.index(0.15)], "u4-1": curves["SR", k][:, -1] - 1,
               "u4-2": curves["SR", k][:, -1] - 2}
    for tn, t in targets.items():
        got = {m: first_reach(curves[m, k], costs[m], t) for m in METHODS}
        e = dict(target=float(t[0]))
        for m in METHODS:
            c, fr = got[m]
            e[m] = dict(frac=float(fr[0]), mib=float(c[0]), frac_ci=[float(v) for v in np.nanpercentile(fr[1:], [2.5, 97.5])],
                        never=float(np.isnan(c[1:]).mean()))
        for m in ("SR", "Sbest", "D", "I"):
            d = got[m][0] - got["F"][0]
            pct = 100 * d / got[m][0]
            e[f"saving_F_vs_{m}"] = dict(mib=[float(d[0]), *(float(v) for v in np.nanpercentile(d[1:], [2.5, 97.5]))],
                                         pct=[float(pct[0]), *(float(v) for v in np.nanpercentile(pct[1:], [2.5, 97.5]))])
        S["capacity"][f"{k}:{tn}"] = e

# ------------------------------------------------------------------------------- 3. per-sample sensitivity
inner = [FRACS.index(f) for f in INNER]
lk = lambda rep, m="F": np.log(V[rep, m, "kl"] + 1e-4).reshape(NA * 4, -1)
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])


def need(em):
    """smallest budget index from which the question is correct at all larger budgets; len = never"""
    ok = np.flip(np.cumprod(np.flip(em, -1), -1), -1)
    return np.where(ok.any(-1), ok.argmax(-1), len(FRACS))


sens = {}
for m in ("F", "SR", "E0"):
    e1, e2 = V[1, m, "em"].reshape(NA * 4, -1), V[2, m, "em"].reshape(NA * 4, -1)
    both = np.concatenate([e1, e2], 1)
    n1, n2 = need(e1), need(e2)
    g = lambda rep: lk(rep, m)[:, FRACS.index(0.05)] - lk(rep, m)[:, FRACS.index(0.30)]
    sens[m] = dict(
        always_right=float((both == 1).all(1).mean()), always_wrong=float((both == 0).all(1).mean()),
        em_changes_with_budget_rep1=float((e1.min(1) != e1.max(1)).mean()),
        need_hist_rep1=np.bincount(n1, minlength=len(FRACS) + 1).tolist(),
        need_identical_across_reps=float((n1 == n2).mean()),
        need_corr_across_reps=corr(n1, n2),
        flip_between_reps=float(np.mean(e1[:, inner] != e2[:, inner])),
        flip_between_5_and_30=float(np.mean(e1[:, FRACS.index(0.05)] != e1[:, FRACS.index(0.30)])),
        logkl_corr_across_reps={str(FRACS[i]): corr(lk(1, m)[:, i], lk(2, m)[:, i]) for i in inner},
        gain_5_to_30_corr_across_reps=corr(g(1), g(2)))
S["sensitivity"] = sens


# ------------------------------------------------------------------------------- 4. headroom
def allocate(value, cost, mean_cost):
    """greedy on each question's upper concave hull; value, cost (n, budgets) -> chosen budget index, mean cost <= target"""
    n = len(value)
    choice = np.zeros(n, int)
    steps = []
    for q in range(n):
        hull = [0]
        for i in range(1, value.shape[1]):
            if value[q, i] <= value[q, hull[-1]] + 1e-12:
                continue
            while len(hull) > 1:
                a, b = hull[-2], hull[-1]
                if (value[q, b] - value[q, a]) * (cost[q, i] - cost[q, a]) <= (value[q, i] - value[q, a]) * (cost[q, b] - cost[q, a]):
                    hull.pop()
                else:
                    break
            hull.append(i)
        for a, b in zip(hull, hull[1:]):
            dc = cost[q, b] - cost[q, a]
            steps.append(((value[q, b] - value[q, a]) / dc, -dc, q, a, b))
    left = mean_cost * n - cost[:, 0].sum()
    steps.sort(reverse=True)
    for _, neg, q, a, b in steps:
        if choice[q] == a and -neg <= left + 1e-9:
            choice[q] = b
            left += neg
    return choice


def pick(v, c):
    return np.take_along_axis(v.reshape(NA * 4, -1), c[:, None], 1).reshape(NA, 4).mean(1)


S["headroom"] = {}
for m in ("F", "SR", "E0"):
    cost = COST[m].reshape(NA * 4, -1)
    for f in MEANS:
        j = FRACS.index(f)
        target = cost[:, j].mean()
        e = {}
        for obj in ("em", "kl"):
            ch = {r: allocate((1 if obj == "em" else -1) * V[r, m, obj].reshape(NA * 4, -1), cost, target) for r in (1, 2)}
            shuffled = rng.permutation(ch[1])
            for k in ("em", "f1", "kl"):
                sc = 1 if k == "kl" else 100
                gain = lambda c, r: sc * (pick(V[r, m, k], c) - art(V[r, m, k])[:, j])
                e[f"{obj}-oracle:{k}"] = dict(naive=ci((gain(ch[1], 1) + gain(ch[2], 2)) / 2),
                                              cross=ci((gain(ch[1], 2) + gain(ch[2], 1)) / 2),
                                              shuffled=ci(gain(shuffled, 1)))
            e[f"{obj}-oracle:share_of_questions_per_budget"] = (np.bincount(ch[1], minlength=len(FRACS)) / (NA * 4)).tolist()
            e[f"{obj}-oracle:mean_mib"] = float(cost[np.arange(NA * 4), ch[1]].mean())
        e["fixed_mean_mib"] = float(target)
        S["headroom"][f"{m}@{f}"] = e


# ------------------------------------------------------------------------------- predictability (inference-time features)
FEATS = ("entropy", "top1", "top5pct", "top15pct", "article_tokens", "question_tokens")


def features(rows):
    out = []
    for r in rows:
        for q in r["q"]:
            a = q["att"].float().numpy()
            c = np.add.reduceat(a, np.arange(0, len(a), 32))
            c = c / c.sum()
            s = np.sort(c)[::-1]
            top = lambda p: s[:max(1, int(round(p * len(s))))].sum()
            out.append([-(c * np.log(c + 1e-12)).sum() / np.log(len(c)), s[0], top(0.05), top(0.15), r["na"], q["lq"]])
    return np.array(out, float)


def ridge(Xtr, Ytr, Xte, lam=10.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Ytr - ym))
    return B @ w + ym


Xc, Xt = features(cal), features(x)
cal_key = lambda f: "U2" if f == 0.0 else "U4" if f == 1.0 else f"F:{cfg['F']}@{f}"
# 0 % and 100 % on calibration: taken from the original calibration run (same articles, same question order)
cal0 = load(ROOT, "work", "calib")
cal_val = {k: np.array([[(cal0[a]["q"][q]["res"][cal_key(f)] if f in (0.0, 1.0) else cal[a]["q"][q]["res"][cal_key(f)])[k]
                         for f in FRACS] for a in range(64) for q in range(4)], float) for k in ("em", "kl")}
tf = {"em": lambda v: v, "kl": lambda v: -np.log(v + 1e-4)}
cost = COST["F"].reshape(NA * 4, -1)
folds = np.repeat(rng.permutation(NA) % 5, 4)
pred = {}
for obj in ("em", "kl"):
    pred["calib", obj] = ridge(Xc, tf[obj](cal_val[obj]), Xt)
    cv = np.zeros((NA * 4, len(FRACS)))
    for k in range(5):
        cv[folds == k] = ridge(Xt[folds != k], tf[obj](V[1, "F", obj].reshape(NA * 4, -1)[folds != k]), Xt[folds == k])
    pred["testcv", obj] = cv
P = {}
for (src, obj), pv in pred.items():
    e = {}
    for f in MEANS:
        j = FRACS.index(f)
        c = allocate(pv, cost, cost[:, j].mean())
        e[str(f)] = {k: ci((1 if k == "kl" else 100) * (pick(V[2, "F", k], c) - art(V[2, "F", k])[:, j])) for k in ("em", "f1", "kl")}
        e[str(f)]["rep1_em"] = ci(100 * (pick(V[1, "F", "em"], c) - art(V[1, "F", "em"])[:, j]))
    # can the predicted gain 5 % -> 30 % rank the realised one (mean of the two noise realisations)?
    lo, hi = FRACS.index(0.05), FRACS.index(0.30)
    real = {r: tf[obj](V[r, "F", obj].reshape(NA * 4, -1)) for r in (1, 2)}
    g = (real[1][:, hi] - real[1][:, lo] + real[2][:, hi] - real[2][:, lo]) / 2
    e["gain_5_to_30_corr"] = corr(pv[:, hi] - pv[:, lo], g)
    P[f"{src}:{obj}"] = e
rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
gain = sum(tf["kl"](V[r, "F", "kl"])[:, :, FRACS.index(0.30)] - tf["kl"](V[r, "F", "kl"])[:, :, FRACS.index(0.05)] for r in (1, 2)).ravel() / 2
P["spearman_feature_vs_logkl_gain"] = {n: corr(rank(Xt[:, i]), rank(gain)) for i, n in enumerate(FEATS)}
S["predictability"] = P

# ------------------------------------------------------------------------------- raw per-sample data
os.makedirs(OUT, exist_ok=True)
json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
with open(os.path.join(OUT, "per_sample.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["article", "question", "rep", "method", "budget", "arm", "em", "f1", "kl", "kv_bytes_est", "prediction"])
    for a in range(NA):
        for q in range(4):
            for rep, ms in ((1, METHODS), (2, ("F", "SR", "I", "E0"))):
                for m in ms:
                    for i, f in enumerate(FRACS):
                        r = rec(a, q, m, f, rep)
                        w.writerow([a, q, rep, m, f, key(m, f, rep), r["em"], round(r["f1"], 4), round(r["kl"], 6),
                                    round(BYTES[m][a, q, i] * MIB) if rep == 1 else "", r["pred"]])
alloc = {f"att_{a}_{q}": x[a]["q"][q]["att"].numpy() for a in range(NA) for q in range(4)}
alloc.update({f"share_{a}_{q}_{n}": s.numpy() for a in range(NA) for q in range(4) for n, s in x[a]["q"][q]["share"].items()})
np.savez_compressed(os.path.join(OUT, "allocations.npz"), **alloc)
print(json.dumps(S, indent=1))
