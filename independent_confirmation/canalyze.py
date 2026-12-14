"""CPU only (PLAN.md sections 4 and 5).  Written and self-tested before any confirmation result was read.
canalyze.py selftest   pairing checks on synthetic data and reproduction of the old D - A interval
canalyze.py            work/test/*.pt -> results/{summary.json,per_question.csv,methods.csv,paired.csv,configs.json}"""
import csv
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
RES = os.path.join(HERE, "results")
SEEDS = (13007, 27183, 59359)
METHODS = ("A", "B", "C", "D", "U")
COMPARISONS = (("D", "A"), ("C", "A"), ("D", "B"), ("B", "A"), ("D", "U"), ("C", "U"))
SRC = ("validation", "train_unused")
METRICS = ("em", "f1", "kl")
NBOOT = 10000


# ------------------------------------------------------------------------------------------------ bootstrap
class Boot:
    """pair = (article, question paragraph).  `keys`: one row per pair (source, article, title).  Every method of a
    comparison is weighted by the same draws, so pairing is kept; seeds are averaged before this class sees them."""

    def __init__(self, keys, kind, seed=0):
        self.idx, self.weights = [], []
        rng = np.random.default_rng(seed)
        for src, g in keys.groupby("source", sort=True):
            idx = g.index.to_numpy()
            units = {}
            for name in ("title", "article"):
                code = pd.factorize(g[name])[0]
                n = code.max() + 1
                draws = rng.integers(0, n, (NBOOT, n))
                mult = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(np.float32)
                units[name] = mult[:, code]  # (NBOOT, pairs)
            w = units["title"] * units["article"] if kind == "twoway" else units[kind]
            self.idx.append(idx)
            self.weights.append(w)
        n_art = [keys.article[i].nunique() for i in self.idx]
        self.share = np.array(n_art) / sum(n_art)  # fixed source weights

    def mean(self, x):
        """x (pairs,) -> (point, replicates)"""
        point = sum(s * x[i].mean() for s, i in zip(self.share, self.idx))
        reps = sum(s * (w @ x[i].astype(np.float32)) / w.sum(1) for s, i, w in zip(self.share, self.idx, self.weights))
        return float(point), reps


def ci(point, reps):
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return [point, float(lo), float(hi)]


def pair_table(df):
    """per-question rows -> keys (one per pair) and arr[method, view][metric] (pairs,); views: each seed and 'mean'"""
    df = df.copy()
    df["pair"] = df.article * 2 + df.question // 2
    g = df.groupby(["method", "seed", "pair"], sort=True)[list(METRICS)].mean()
    keys = df.drop_duplicates("pair").sort_values("pair")[["pair", "source", "article", "title"]].reset_index(drop=True)
    seeds = sorted(df.seed.unique())
    arr = {}
    for m in df.method.unique():
        for s in seeds:
            x = g.loc[m, s]
            assert (x.index.to_numpy() == keys.pair.to_numpy()).all(), (m, s, "pairs not aligned")
            arr[m, str(s)] = {k: x[k].to_numpy() * (1 if k == "kl" else 100) for k in METRICS}
        arr[m, "mean"] = {k: np.mean([arr[m, str(s)][k] for s in seeds], axis=0) for k in METRICS}
    return keys, arr


def compare(boot, arr, p, q, view):
    out = {k: ci(*boot.mean(arr[p, view][k] - arr[q, view][k])) for k in METRICS}
    (a, ar), (b, br) = boot.mean(arr[p, view]["kl"]), boot.mean(arr[q, view]["kl"])
    out["kl_reduction"] = ci(1 - a / b, 1 - ar / br)
    return out


# ------------------------------------------------------------------------------------------------ verdict
def verdict(d):
    """d[view] = compare() of D - A on the combined set with the title bootstrap; every sub-condition is listed"""
    m, s = d["mean"], {str(x): d[str(x)] for x in SEEDS}
    seeds = lambda k: {x: round(v[k][0], 4) for x, v in s.items()}

    def cond(ok, value, category):
        return dict(passed=bool(ok), value=value, failure=None if ok else category)

    weak, seed, unsure = "效果不足", "seed 不一致", "統計證據不足"
    c1 = {"EM >= +3": cond(m["em"][0] >= 3, m["em"][0], weak),
          "EM CI low > 0": cond(m["em"][1] > 0, m["em"][1], unsure),
          "EM > 0 in all 3 seeds": cond(all(v["em"][0] > 0 for v in s.values()), seeds("em"), seed)}
    c2 = {"F1 >= +2": cond(m["f1"][0] >= 2, m["f1"][0], weak),
          "F1 CI low > 0": cond(m["f1"][1] > 0, m["f1"][1], unsure),
          "KL reduction >= 20%": cond(m["kl_reduction"][0] >= 0.2, m["kl_reduction"][0], weak),
          "EM >= 0": cond(m["em"][0] >= 0, m["em"][0], weak),
          "F1 > 0 in all 3 seeds": cond(all(v["f1"][0] > 0 for v in s.values()), seeds("f1"), seed),
          "KL reduction > 0 in all 3 seeds": cond(all(v["kl_reduction"][0] > 0 for v in s.values()), seeds("kl_reduction"),
                                                  seed)}
    extra = {"mean EM > 0": cond(m["em"][0] > 0, m["em"][0], weak),
             "EM > 0 in >= 2 seeds": cond(sum(v["em"][0] > 0 for v in s.values()) >= 2, seeds("em"), seed),
             "no seed EM < -1": cond(all(v["em"][0] >= -1 for v in s.values()), seeds("em"), seed)}
    all_of = lambda c: all(x["passed"] for x in c.values())
    opposite = any(a["em"][1] > 0 and b["em"][2] < 0 for a in s.values() for b in s.values())
    original_go = all_of(c1) or all_of(c2)
    original_stop = m["em"][2] < 2 and not all_of(c2)
    original = "GO" if original_go else "STOP" if original_stop else "INCONCLUSIVE"
    final = ("GO" if original_go and all_of(extra) else
             "STOP" if original_stop and not opposite else "INCONCLUSIVE")
    return dict(condition1=c1, condition2=c2, extra_go=extra, stop_em_ci_high_below_2=bool(m["em"][2] < 2),
                em_ci_high=m["em"][2], seeds_clearly_opposite=bool(opposite), original_rule=original, verdict=final)


def source_consistency(d_val, d_train):
    """PLAN.md section 5: opposite signs of the D - A point estimates with the negative one <= -1"""
    out = {}
    for k in ("em", "f1"):
        a, b = d_val[k][0], d_train[k][0]
        out[k] = dict(validation=a, train_unused=b, clearly_opposite=bool(a * b < 0 and min(a, b) <= -1))
    return out


def noninferiority(d):
    out = {}
    for k in ("em", "f1"):
        _, lo, hi = d[k]
        out[k] = "within 1 point" if lo > -1 else "exceeds 1 point" if hi < -1 else "INCONCLUSIVE"
    return out


# ------------------------------------------------------------------------------------------------ self-test
def selftest():
    rng = np.random.default_rng(1)
    rows = []
    for art in range(40):
        base = rng.random(4)
        for q in range(4):
            for m, off in (("A", 0.0), ("D", 0.1)):
                for si, s in enumerate(SEEDS):
                    rows.append(dict(source=SRC[art % 2], article=art, question=q, title=f"t{(art + q // 2) % 17}", seed=s,
                                     method=m, em=base[q] + off + (si - 1) * 0.02 * (m == "D"), f1=base[q] + off, kl=0.2 - off))
    keys, arr = pair_table(pd.DataFrame(rows))
    for kind in ("title", "article", "twoway"):
        b = Boot(keys, kind)
        d = compare(b, arr, "D", "A", "mean")
        assert np.allclose(d["em"], 10, atol=1e-3) and np.allclose(d["f1"], 10, atol=1e-3), (kind, d)  # pairing is exact
        assert np.allclose(d["kl_reduction"], 0.5, atol=1e-4), (kind, d)
        assert np.allclose(compare(b, arr, "D", "A", str(SEEDS[0]))["em"], 8, atol=1e-3)
    # the old interval: article bootstrap, one source, two seeds
    p = pd.read_csv(os.path.join(ROOT, "dynamic_refinement", "results", "per_sample_test.csv"))
    p = p[p.method.isin(["A", "D"])].assign(source="old", title="x")
    keys, arr = pair_table(p)
    d = compare(Boot(keys, "article"), arr, "D", "A", "mean")
    print("old D - A, article bootstrap:", {k: [round(v, 3) for v in x] for k, x in d.items()})
    for k, want in (("em", (2.08, 0.95, 3.25)), ("f1", (2.40, 1.51, 3.31))):
        assert np.allclose(d[k], want, atol=0.01), (k, d[k])
    print("selftest passed")


# ------------------------------------------------------------------------------------------------ main
def load_rows():
    import torch
    sys.path[:0] = [os.path.join(ROOT, "src")]
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    import worker as W
    from data import MODEL_PATH
    from export import kv_bytes
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    arts = torch.load(os.path.join(OUT, "confirm.pt"), weights_only=False)
    man = pd.read_csv(os.path.join(HERE, "manifest.csv")).set_index(["article", "question_index"])
    n = 0
    while n < len(arts) and os.path.exists(os.path.join(OUT, "test", f"{n}.pt")):
        n += 1
    meta_masks = dict(A=0, B=1, C=1, D=2)  # chunk masks sent with the request
    rows, runs = [], []
    for i in range(n):
        a, r = arts[i], torch.load(os.path.join(OUT, "test", f"{i}.pt"), weights_only=False)
        runs.append(r)
        na, B = r["na"], r["B"]
        for qi, q in enumerate(a["questions"]):
            lq = len(q["ids"])
            for seed in SEEDS:
                res = r["seed"][seed][qi]["res"]
                for m in METHODS:
                    x = res[m]
                    gen = len(tok(x["pred"], add_special_tokens=False)["input_ids"]) + 1
                    every = [W.em_f1(x["pred"], g) for g in q["golds"]]
                    chunk = math.ceil(na / 32) / 8
                    if m == "U":
                        no_meta, meta = kv_bytes(na, na, lq, gen, "u4"), 0.0
                    else:
                        no_meta = kv_bytes(na, B, lq, gen, "mixed") - chunk
                        meta = meta_masks[m] * chunk
                    bytes_ = no_meta + meta
                    scales = (na + lq + gen) * 32 * 16 * 2
                    rows.append(dict(article=i, source=a["source"], question=qi, squad_id=man.squad_id[i, qi],
                                     title=q["title"], seed=seed, method=m, em=x["em"], f1=x["f1"],
                                     em_allgold=max(e for e, _ in every), f1_allgold=max(f for _, f in every), kl=x["kl"],
                                     gold_top1=x["gold"], cells=x["cells"], pos0=x["pos0"], k_share=x["k"],
                                     answer_cover=x["cover"], article_tokens=na, budget_tokens=na if m == "U" else B,
                                     article_code_bits=4.0 if m == "U" else 2 + 2 * x["cells"] / (na * 512),
                                     kv_bytes=bytes_, scale_bytes=scales, metadata_bytes=meta,
                                     prediction=x["pred"]))
    return pd.DataFrame(rows), runs, arts[:n]


def main():
    import torch
    os.makedirs(RES, exist_ok=True)
    df, runs, arts = load_rows()
    n = len(arts)
    keys, arr = pair_table(df)
    sets = {"validation": keys.source == "validation", "train_unused": keys.source == "train_unused",
            "combined": keys.source.notna()}
    boots, data = {}, {}
    for name, mask in sets.items():
        k = keys[mask].reset_index(drop=True)
        data[name] = {key: {m: v[mask.to_numpy()] for m, v in x.items()} for key, x in arr.items()}
        boots[name] = {kind: Boot(k, kind) for kind in ("title", "article", "twoway")}
    views = [str(s) for s in SEEDS] + ["mean"]

    table = {s: {m: {v: {k: ci(*boots[s]["title"].mean(data[s][m, v][k])) for k in METRICS} for v in views}
                 for m in METHODS} for s in sets}
    diffs = {s: {kind: {f"{p}-{q}": {v: compare(boots[s][kind], data[s], p, q, v) for v in views} for p, q in COMPARISONS}
                 for kind in boots[s]} for s in sets}
    d = diffs["combined"]["title"]["D-A"]
    verdicts = verdict(d)
    consistency = source_consistency(diffs["validation"]["title"]["D-A"]["mean"],
                                     diffs["train_unused"]["title"]["D-A"]["mean"])
    consistency["inconsistent"] = any(x["clearly_opposite"] for x in consistency.values() if isinstance(x, dict))
    # between-source difference (independent draws)
    bt = {s: boots[s]["title"] for s in SRC}
    for k in ("em", "f1"):
        (a, ar), (b, br) = (bt[s].mean(data[s]["D", "mean"][k] - data[s]["A", "mean"][k]) for s in SRC)
        consistency[k]["validation_minus_train"] = ci(a - b, ar - br[np.random.default_rng(1).permutation(NBOOT)])
    consistency["validation_alone_ci_low_above_0"] = {
        k: bool(diffs["validation"]["title"]["D-A"]["mean"][k][1] > 0) for k in ("em", "f1")}
    seed_var = {s: {c: {k: dict(values=[diffs[s]["title"][c][str(x)][k][0] for x in SEEDS],
                                sd=float(np.std([diffs[s]["title"][c][str(x)][k][0] for x in SEEDS], ddof=1)))
                        for k in (*METRICS, "kl_reduction")} for c in diffs[s]["title"]} for s in sets}

    # every gold answer (supplement; CPU only, from the saved predictions)
    allg = df.drop(columns=["em", "f1"]).rename(columns={"em_allgold": "em", "f1_allgold": "f1"})
    k2, a2 = pair_table(allg)
    supplement = {}
    for s in ("validation", "combined"):
        mask = sets[s].to_numpy()
        sub = {key: {m: v[mask] for m, v in x.items()} for key, x in a2.items()}
        supplement[s] = dict(
            methods={m: {k: ci(*boots[s]["title"].mean(sub[m, "mean"][k])) for k in ("em", "f1")} for m in METHODS},
            diffs={f"{p}-{q}": {v: {k: x for k, x in compare(boots[s]["title"], sub, p, q, v).items() if k in ("em", "f1")}
                                for v in views} for p, q in COMPARISONS})

    # cost, capacity, configuration
    cost = df.groupby(["method", "seed"])[["kv_bytes", "scale_bytes", "metadata_bytes", "article_code_bits", "cells",
                                           "pos0", "k_share", "answer_cover", "budget_tokens"]].mean()
    cost = {m: dict(cost.loc[m].mean()) for m in METHODS}
    for m in METHODS:
        cost[m]["kv_mib"] = cost[m]["kv_bytes"] / 2 ** 20
        cost[m]["bytes_saving_vs_u4"] = 1 - cost[m]["kv_bytes"] / cost["U"]["kv_bytes"]
    na = np.array([r["na"] for r in runs])
    B = np.array([r["B"] for r in runs])
    lmax = np.array([r["lmax"] for r in runs])
    qs = [q for r in runs for s in SEEDS for q in r["seed"][s]]
    clock = json.load(open(os.path.join(OUT, "clock.json")))
    checks = json.load(open(os.path.join(OUT, "check_clock.json")))
    runtime = dict(
        attention_ms_median=1000 * float(np.median([t for r in runs for t in r["att_seconds"]])),
        cpu_select_ms_median={m: 1000 * float(np.median([q["select_seconds"][m] for q in qs])) for m in "ABCD"},
        peak_gpu_gib=max(r["peak_gib"] for r in runs),
        full_precision_article_kv_mib=float(na.mean() * 2048 * 32 * 2 / 2 ** 20),
        gpu_wall_minutes_run=(clock["end"] - clock["start"]) / 60, gpu_minutes_checks=checks["seconds"] / 60,
        workers_started=clock["workers_started"], test_article_gpu_minutes=sum(r["seconds"] for r in runs) / 60,
        sens_gpu_minutes=sum(torch.load(os.path.join(OUT, "sens", f), weights_only=False)["seconds"]
                             for f in os.listdir(os.path.join(OUT, "sens")) if f.endswith(".pt")) / 60)
    exact_frac = B / na
    configs = dict(rotation_seeds=list(SEEDS), rule="B = round(0.05 * (Na + Lmax)) - Lmax",
                   budget_over_article_tokens=dict(mean=float(exact_frac.mean()), min=float(exact_frac.min()),
                                                   max=float(exact_frac.max())),
                   share_of_prompt_4bit_mean=float(((B + lmax) / (na + lmax)).mean()),
                   rounding_error_tokens_max_abs=float(np.abs(B - (0.05 * (na + lmax) - lmax)).max()),
                   k_positions=dict(B="B in every layer and head, K and V", C="2B for K, 0 for V",
                                    D="round(1.5B) for K, 2B - round(1.5B) for V"),
                   static_A={})
    tabs = torch.load(os.path.join(OUT, "tables.pt"), weights_only=False)["all"]
    sys.path.insert(0, os.path.join(ROOT, "strong_static"))
    import sslib as S
    m_na, m_B = int(np.median(na)), int(np.median(B))
    for si, seed in enumerate(SEEDS):
        mask = S.mask("headkv:fisher", m_na, m_B, tabs[si]).float()
        fill = mask.sum(-1) / (m_na - 1)
        configs["static_A"][str(seed)] = dict(
            article_tokens=m_na, budget=m_B,
            slots=[dict(layer=int(l), kv="KV"[int(k)], head=int(h), fill=round(float(fill[l, k, h]), 4))
                   for l, k, h in (fill > 0).nonzero()])

    out = dict(n_articles=n, n_by_source={s: sum(a["source"] == s for a in arts) for s in SRC},
               n_question_titles={s: int(keys[keys.source == s].title.nunique()) for s in SRC},
               verdict=verdicts, source_consistency=consistency, noninferiority_D_vs_U=noninferiority(
                   diffs["combined"]["title"]["D-U"]["mean"]),
               table=table, diffs=diffs, seed_variation=seed_var, all_gold_supplement=supplement, cost=cost, runtime=runtime)
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    json.dump(configs, open(os.path.join(RES, "configs.json"), "w"), indent=1)
    torch.save(tabs, os.path.join(RES, "tables_new_seeds.pt"))
    df.to_csv(os.path.join(RES, "per_question.csv"), index=False, float_format="%.6g")
    with open(os.path.join(RES, "methods.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "method", "view", "metric", "value", "ci_low", "ci_high"])
        for s, x in table.items():
            for m, y in x.items():
                for v, z in y.items():
                    for k, val in z.items():
                        w.writerow([s, m, v, k, *(round(t, 6) for t in val)])
    with open(os.path.join(RES, "paired.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "bootstrap", "answers", "comparison", "view", "metric", "diff", "ci_low", "ci_high"])
        for s, x in diffs.items():
            for kind, y in x.items():
                for c, z in y.items():
                    for v, e in z.items():
                        for k, val in e.items():
                            w.writerow([s, kind, "first", c, v, k, *(round(t, 6) for t in val)])
        for s, x in supplement.items():
            for c, z in x["diffs"].items():
                for v, e in z.items():
                    for k, val in e.items():
                        w.writerow([s, "title", "all", c, v, k, *(round(t, 6) for t in val)])

    print("articles", n, out["n_by_source"], out["n_question_titles"])
    for s in sets:
        print(f"\n== {s}   em f1 kl (mean of seeds)  | per seed em")
        for m in METHODS:
            t = table[s][m]
            print(f"  {m}", " ".join(f"{t['mean'][k][0]:.3f}" for k in METRICS), "|",
                  " / ".join(f"{t[str(x)]['em'][0]:.2f},{t[str(x)]['f1'][0]:.2f},{t[str(x)]['kl'][0]:.3f}" for x in SEEDS))
        for c in diffs[s]["title"]:
            for v in views:
                e = diffs[s]["title"][c][v]
                print(f"  {c} {v:6s}", "  ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in e.items()))
        for kind in ("article", "twoway"):
            e = diffs[s][kind]["D-A"]["mean"]
            print(f"  D-A {kind:7s}", "  ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in e.items()))
    for k in ("verdict", "source_consistency", "noninferiority_D_vs_U", "cost", "runtime"):
        print(k, json.dumps(out[k], indent=1, ensure_ascii=False, default=float))
    for s, x in supplement.items():
        print("all-gold", s, {m: [round(x["methods"][m][k][0], 2) for k in ("em", "f1")] for m in METHODS})
        print("   D-A", x["diffs"]["D-A"]["mean"], "D-U", x["diffs"]["D-U"]["mean"])


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
