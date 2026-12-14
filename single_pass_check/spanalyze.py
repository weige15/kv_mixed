"""CPU only (PLAN.md sections 4-6 and 9).  Written before any result of this study was read.
spanalyze.py selftest   pairing and decision rules on synthetic data
spanalyze.py            -> results/{per_question.csv,methods.csv,paired.csv,buckets.csv,old_new.csv,summary.json,
                           gpu_usage.json,tables.md}
spanalyze.py report     report_template.md + tables.md -> RESULT_SINGLE_PASS.md"""
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
RES = os.path.join(HERE, "results")
SEEDS = (4242, 777)
VIEWS = ("mean", "4242", "777")
METHODS = ("exact", "u2", "u4", "static", "dynamic", "local")
NAME = dict(exact="Exact", u2="Uniform 2-bit", u4="Uniform 4-bit", static="Static HeadKV", dynamic="Dynamic D",
            local="Layer-local D")
PAIRS = (("u2", "exact"), ("u4", "exact"), ("static", "u2"), ("static", "u4"), ("dynamic", "static"), ("local", "static"),
         ("local", "dynamic"), ("local", "u4"), ("local", "u2"))
BUCKETS = ("1", "2", "3-5", "6-10", "11+")
PCT = ("em", "f1", "top1_all", "top1_rest", "agree")
METRICS = ("em", "f1", "kl_rest", "kl_all")
NBOOT = 10000


def bucket(n):
    return "1" if n == 1 else "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11+"


# ------------------------------------------------------------------------------------------------ statistics
def per_article(df, metric, method, view):
    """article -> mean over its questions (and seeds for view 'mean'); NaN = no eligible question"""
    x = df[df.method == method]
    if view != "mean":
        x = x[x.seed == int(view)]
    s = x.groupby("article", sort=True)[metric].mean()
    return s.reindex(np.sort(df.article.unique())).to_numpy(float) * (100 if metric in PCT else 1)


class Boot:
    def __init__(self, df):
        self.df, n = df, df.article.nunique()
        self.idx = np.random.default_rng(0).integers(0, n, (NBOOT, n))
        self.cache = {}

    def arr(self, metric, method, view):
        key = metric, method, view
        if key not in self.cache:
            self.cache[key] = per_article(self.df, metric, method, view)
        return self.cache[key]

    @staticmethod
    def ci(point, reps):
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
        return [float(point), float(lo), float(hi)]

    def value(self, metric, method, view):
        a = self.arr(metric, method, view)
        return self.ci(np.nanmean(a), np.nanmean(a[self.idx], 1))

    def diff(self, metric, p, q, view):
        d = self.arr(metric, p, view) - self.arr(metric, q, view)
        return self.ci(np.nanmean(d), np.nanmean(d[self.idx], 1))

    def rel(self, metric, p, q, view):
        """relative change of the mean of p over q; None when q is zero (exact)"""
        a, b = self.arr(metric, p, view), self.arr(metric, q, view)
        keep = ~np.isnan(a)
        if np.nanmean(b) <= 1e-12:
            return None
        a, b = np.where(keep, a, np.nan), np.where(keep, b, np.nan)
        return self.ci(np.nanmean(a) / np.nanmean(b) - 1, np.nanmean(a[self.idx], 1) / np.nanmean(b[self.idx], 1) - 1)

    def compare(self, p, q):
        out = {}
        for v in VIEWS:
            out[v] = {m: self.diff(m, p, q, v) for m in METRICS}
            for m in ("kl_rest", "kl_all"):
                out[v][m + "_rel"] = self.rel(m, p, q, v)
        return out


def decide(c):
    """c[(p, q)] = Boot.compare(p, q); the rules of PLAN.md section 9"""
    u2, su4 = c["u2", "exact"]["mean"], c["static", "u4"]["mean"]
    ls, ld = c["local", "static"], c["local", "dynamic"]
    m = ls["mean"]
    s1 = u2["em"][1] > -1 and u2["f1"][1] > -1
    s2 = (su4["em"][0] >= -1 and su4["f1"][0] >= -1 and m["em"][2] < 1 and m["f1"][2] < 1
          and m["kl_rest_rel"][0] > -.20)
    s3 = any(ld["mean"][k][2] < -1 and all(ld[str(s)][k][0] < -1 for s in SEEDS) for k in ("em", "f1"))
    big = [k for k in ("em", "f1") if m[k][0] >= 1]
    go = {"G1 EM or F1 >= +1 vs static": bool(big),
          "G2 the other metric >= -0.5": bool(big) and all(m[k][0] >= -.5 for k in ("em", "f1")),
          "G3 KL (excl. first) reduced >= 20% vs static": m["kl_rest_rel"][0] <= -.20,
          "G4 both seeds agree": bool(big) and any(all(ls[str(s)][k][0] > 0 for s in SEEDS) for k in big)
          and all(ls[str(s)]["kl_rest"][0] < 0 for s in SEEDS),
          "G5 EM and F1 >= -1 vs dynamic": all(ld["mean"][k][0] >= -1 for k in ("em", "f1"))}
    go = {k: bool(v) for k, v in go.items()}
    stop = {"S1 uniform 2-bit ~ exact": bool(s1), "S2 static ~ 4-bit and no headroom": bool(s2),
            "S3 local loses dynamic quality": bool(s3)}
    label = "STOP" if any(stop.values()) else "GO" if all(go.values()) else "INCONCLUSIVE"
    return dict(label=label, go=go, stop=stop)


# ------------------------------------------------------------------------------------------------ loading
def finished_prefix():
    dev = json.load(open(os.path.join(ROOT, "early_attention", "dev128.json")))
    out = []
    for i in dev[:json.load(open(os.path.join(OUT, "n.json")))["n"]]:
        if not os.path.exists(os.path.join(OUT, "run", f"{i}.pt")):
            break
        out.append(i)
    return out


def load_rows(ids):
    import torch
    sys.path[:0] = [os.path.join(ROOT, "src")]
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    from data import MODEL_PATH
    from export import kv_bytes
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    data = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    load = lambda *p: torch.load(os.path.join(ROOT, *p), weights_only=False)
    first_text = lambda t: "" if t in (128001, 128008, 128009) else tok.decode([t]).strip().split("\n")[0].strip()
    import worker as W
    rows, checks = [], dict(old_kl_max_diff=0.0, old_new_exact_pred_differ=0, scores_differ=0, first_token_differ=0,
                            first_kl_max=0.0, pad_differ=0, question_seed_pairs=0)
    secs = []
    for i in ids:
        r = load("single_pass_check", "work", "run", f"{i}.pt")
        secs.append(r["seconds"])
        na, B = r["na"], r["B"]
        s1 = load("early_attention", "work", "test", f"{i}.pt")
        o42 = load("work", "test", f"{i}.pt")
        o777 = load("explore_budget", "work", "xtest", f"{i}.pt")
        for seed in SEEDS:
            for qi, x in enumerate(r["seed"][seed]):
                q = data[i]["questions"][qi]
                ex = x["res"]["exact"]
                checks["question_seed_pairs"] += 1
                checks["old_kl_max_diff"] = max(checks["old_kl_max_diff"], max(x["old_kl_diff"].values()))
                checks["scores_differ"] += not x["scores_equal"]
                checks["pad_differ"] += not x["pad_same"]
                teacher = o42["q"][qi]["teacher"]
                if seed == SEEDS[0]:
                    checks["old_new_exact_pred_differ"] += teacher["pred"] != ex["pred"]
                for n in METHODS:
                    y = x["res"][n]
                    checks["first_token_differ"] += y["toks"][:1] != ex["toks"][:1]
                    checks["first_kl_max"] = max(checks["first_kl_max"], abs(y["kl"][0]))
                    cells = dict(exact=None, u2=0, u4=na * 512).get(n, y.get("cells"))
                    T = na + x["lq"] + len(y["toks"]) + 1
                    if n == "exact":
                        kvb, bits_art = T * 32 * 2048 * 2, 16.0
                    else:
                        kind = n if n in ("u2", "u4") else "mixed"
                        kvb = kv_bytes(na, cells / 512, x["lq"], len(y["toks"]) + 1, kind)
                        if kind == "mixed":
                            kvb += r["meta"][n] - math.ceil(na / 32) / 8
                        bits_art = 2 + 2 * cells / (na * 512)
                    base = dict(article=i, question=qi, seed=seed, method=n, ngold=x["ngold"], bucket=bucket(x["ngold"]))
                    kl_rest = lambda v: float(np.mean(v[1:])) if len(v) > 1 else np.nan
                    rows.append(dict(base, flow="single_pass", em=y["em"], f1=y["f1"], pred=y["pred"],
                                     kl_all=float(np.mean(y["kl"])), kl_rest=kl_rest(y["kl"]),
                                     top1_all=float(np.mean(y["top1"])), top1_rest=kl_rest(y["top1"]),
                                     agree=float(y["pred"] == ex["pred"]), gen_tokens=len(y["toks"]),
                                     first_only_pred=first_text(x["first"]),
                                     first_only_em=W.em_f1(first_text(x["first"]), q["answer"])[0],
                                     first_differs=float(y["toks"][:1] != ex["toks"][:1]), cells=cells,
                                     kv_bytes=kvb, article_code_bits=bits_art,
                                     total_bits=kvb * 8 / (T * 32 * 2048)))
                    # ---------------- old flow (saved results; per-position KL from this run's reference pass)
                    if n == "exact":
                        ref, kls, tops, ofirst = teacher, [0.0] * x["ngold"], None, x["first"]
                    else:
                        if n in ("u2", "u4"):
                            ref = o42["q"][qi]["res"][n.upper()] if seed == 4242 else o777["q"][qi]["res2"][n.upper()]
                        else:
                            ref = s1["seed"][seed][qi]["res"][dict(static="A", dynamic="D", local="C")[n]]
                        kls, tops, ofirst = y["old_kl"], y["old_top1"], y["old_first"]
                    rows.append(dict(base, flow="rerun_question", em=ref["em"], f1=ref["f1"], pred=ref["pred"],
                                     kl_all=float(ref.get("kl", 0.0)), kl_rest=kl_rest(kls),
                                     top1_all=float(np.mean(tops)) if tops else np.nan,
                                     top1_rest=kl_rest(tops) if tops else np.nan,
                                     agree=float(ref["pred"] == teacher["pred"]),
                                     first_differs=float(ofirst != x["first"])))
    return pd.DataFrame(rows), checks, secs


# ------------------------------------------------------------------------------------------------ tables
def f(x, d=2):
    if x is None:
        return "–"
    return f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]"


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def analyse(df, checks, secs):
    new, old = df[df.flow == "single_pass"], df[df.flow == "rerun_question"]
    bn, bo = Boot(new), Boot(old)
    n_art = new.article.nunique()
    summary = dict(n_articles=n_art, n_questions=int(len(new) / len(METHODS) / len(SEEDS)), checks=checks,
                   methods={}, paired={}, buckets={}, short={}, old_new={})
    tables = {}
    # ---- methods
    mrows = []
    for n in METHODS:
        summary["methods"][n] = {}
        for v in VIEWS:
            x = new[new.method == n] if v == "mean" else new[(new.method == n) & (new.seed == int(v))]
            val = {m: bn.value(m, n, v) for m in ("em", "f1", "kl_all", "kl_rest", "top1_all", "top1_rest", "agree")}
            extra = dict(gen_tokens=float(x.gen_tokens.mean()), kv_mib=float(x.kv_bytes.mean() / 2 ** 20),
                         article_code_bits=float(x.article_code_bits.mean()), total_bits=float(x.total_bits.mean()),
                         first_token_differs=int(x.first_differs.sum()))
            summary["methods"][n][v] = dict(val, **extra)
            for m, z in val.items():
                mrows.append(dict(method=n, view=v, metric=m, value=z[0], ci_low=z[1], ci_high=z[2]))
            for m, z in extra.items():
                mrows.append(dict(method=n, view=v, metric=m, value=z))
    head = ["方法", "EM", "F1", "KL 排除第1位", "KL 含第1位", "top-1 排除／含", "與 Exact 一致", "生成 token", "KV MiB",
            "文章 code bits", "整體 bits", "第1 token 不同"]
    for v in VIEWS:
        rows = []
        for n in METHODS:
            y = summary["methods"][n][v]
            rows.append([NAME[n], f"{y['em'][0]:.2f}", f"{y['f1'][0]:.2f}", f"{y['kl_rest'][0]:.4f}", f"{y['kl_all'][0]:.4f}",
                         f"{y['top1_rest'][0]:.2f} / {y['top1_all'][0]:.2f}", f"{y['agree'][0]:.2f}%",
                         f"{y['gen_tokens']:.2f}", f"{y['kv_mib']:.1f}", f"{y['article_code_bits']:.3f}",
                         f"{y['total_bits']:.3f}", y["first_token_differs"]])
        tables["methods_" + v] = md(head, rows)
    # ---- paired
    comp = {(p, q): bn.compare(p, q) for p, q in PAIRS}
    prows = []
    for (p, q), c in comp.items():
        summary["paired"][f"{p}-{q}"] = c
        for v in VIEWS:
            for m, z in c[v].items():
                if z is not None:
                    prows.append(dict(comparison=f"{p}-{q}", view=v, metric=m, diff=z[0], ci_low=z[1], ci_high=z[2]))
    pct = lambda z: None if z is None else [100 * t for t in z]
    for v in VIEWS:
        tables["paired_" + v] = md(
            ["比較", "EM", "F1", "KL 排除第1位（絕對）", "KL 相對 % （排除）", "KL 含第1位（絕對）", "KL 相對 % （含）"],
            [[f"{NAME[p]} − {NAME[q]}", f(c[v]["em"]), f(c[v]["f1"]), f(c[v]["kl_rest"], 4), f(pct(c[v]["kl_rest_rel"]), 1),
              f(c[v]["kl_all"], 4), f(pct(c[v]["kl_all_rel"]), 1)] for (p, q), c in comp.items()])
    summary["decision"] = decide(comp)
    # ---- answer length buckets
    brows, t_val, t_diff = [], [], []
    total = summary["n_questions"]
    for b in BUCKETS + ("2+",):
        x = new[new.bucket != "1"] if b == "2+" else new[new.bucket == b]
        nq = len(x) // len(METHODS) // len(SEEDS)
        boot = Boot(x)
        y = dict(questions=nq, share=nq / total, methods={}, diffs={})
        for n in METHODS:
            y["methods"][n] = {m: (None if b == "1" and m == "kl_rest" else boot.value(m, n, "mean"))
                               for m in ("em", "f1", "kl_rest")}
            z = y["methods"][n]
            brows.append(dict(bucket=b, questions=nq, share=nq / total, method=n,
                              **{m: (z[m] and z[m][0]) for m in z}))
        for p, q in (("dynamic", "static"), ("local", "static")):
            y["diffs"][f"{p}-{q}"] = {m: (None if b == "1" and m == "kl_rest" else boot.diff(m, p, q, "mean"))
                                      for m in ("em", "f1", "kl_rest")}
        summary["buckets"][b] = y
        get = lambda n, m, d: "–" if y["methods"][n][m] is None else f"{y['methods'][n][m][0]:.{d}f}"
        t_val.append([b, f"{nq} ({100 * nq / total:.1f}%)"] + [f"{get(n, 'em', 1)} / {get(n, 'f1', 1)} / {get(n, 'kl_rest', 3)}"
                                                               for n in METHODS])
        t_diff.append([b, nq] + [f(y["diffs"][k][m], 3 if m == "kl_rest" else 2)
                                 for k in ("dynamic-static", "local-static") for m in ("em", "f1", "kl_rest")])
    tables["bucket_values"] = md(["gold token 數", "題數"] + [NAME[n] for n in METHODS], t_val)
    tables["bucket_diffs"] = md(["gold token 數", "題數", "Dyn−Static EM", "Dyn−Static F1", "Dyn−Static KL",
                                 "Local−Static EM", "Local−Static F1", "Local−Static KL"], t_diff)
    # ---- short answers
    wide = new.pivot_table(index=["article", "question", "seed"], columns="method", values="em", aggfunc="first")
    preds = new.pivot_table(index=["article", "question", "seed"], columns="method", values="pred", aggfunc="first")
    ex = new[new.method == "exact"]
    one = new.drop_duplicates(["article", "question"])
    s = dict(question_seed_pairs=int(len(wide)),
             em_differs_across_methods=float((wide.nunique(axis=1) > 1).mean()),
             pred_differs_across_methods=float((preds.nunique(axis=1) > 1).mean()),
             exact_em_changed_by_later_tokens=float((ex.em != ex.first_only_em).mean()),
             exact_pred_fixed_after_first=float((ex.pred == ex.first_only_pred).mean()),
             effective_tokens_excl_first=int((one.ngold - 1).sum()), total_gold_tokens=int(one.ngold.sum()),
             questions_without_token_excl_first=int((one.ngold == 1).sum()), per_method={})
    for n in METHODS:
        x = new[new.method == n]
        s["per_method"][n] = dict(done_after_first=float((x.gen_tokens <= 1).mean()),
                                  em_changed_by_later_tokens=float((x.em != x.first_only_em).mean()))
    s["by_bucket"] = {b: dict(done_after_first=float((ex[ex.bucket == b].gen_tokens <= 1).mean()),
                              em_differs_across_methods=float((wide[ex.set_index(["article", "question", "seed"]).bucket
                                                                    .reindex(wide.index) == b].nunique(axis=1) > 1).mean()))
                      for b in BUCKETS}
    summary["short"] = s
    tables["short_methods"] = md(["方法", "第 1 token 後即完成", "最終 EM ≠ 只取第 1 token 的 EM"],
                                 [[NAME[n], f"{100 * y['done_after_first']:.1f}%", f"{100 * y['em_changed_by_later_tokens']:.1f}%"]
                                  for n, y in s["per_method"].items()])
    tables["short_buckets"] = md(["gold token 數", "Exact 第 1 token 後即完成", "六組 EM 不全相同"],
                                 [[b, f"{100 * y['done_after_first']:.1f}%", f"{100 * y['em_differs_across_methods']:.1f}%"]
                                  for b, y in s["by_bucket"].items()])
    # ---- old vs new flow, same articles / questions / seeds
    both = Boot(pd.concat([new.assign(method=new.method + "|new"), old.assign(method=old.method + "|old")]))
    orows, t_old, t_first = [], [], []
    for n in METHODS:
        y = {}
        for m in ("em", "f1", "kl_all", "kl_rest", "agree"):
            y[m] = dict(old=bo.value(m, n, "mean"), new=bn.value(m, n, "mean"),
                        delta=both.diff(m, n + "|new", n + "|old", "mean"))
            orows.append(dict(item=n, metric=m, old=y[m]["old"][0], new=y[m]["new"][0], delta=y[m]["delta"][0],
                              delta_low=y[m]["delta"][1], delta_high=y[m]["delta"][2]))
        y["old_first_token_differs"] = float(old[old.method == n].first_differs.mean())
        summary["old_new"][n] = y
        d = lambda m: 3 if m.startswith("kl") else 2
        t_old.append([NAME[n]] + [f"{y[m]['old'][0]:.{d(m)}f} → {y[m]['new'][0]:.{d(m)}f} ({f(y[m]['delta'], d(m))})"
                                  for m in ("em", "f1", "kl_rest", "kl_all")])
        t_first.append([NAME[n], f"{100 * y['old_first_token_differs']:.2f}%"])
    tables["old_new"] = md(["方法", "EM 舊→新 (差)", "F1", "KL 排除第1位", "KL 含第1位"], t_old)
    tables["old_first"] = md(["方法", "舊流程第 1 token ≠ Exact"], t_first)
    t_gap, summary["gaps"] = [], {}
    for p, q in PAIRS:
        y = {}
        for m in ("em", "f1", "kl_rest"):
            a, b = bn.arr(m, p, "mean") - bn.arr(m, q, "mean"), bo.arr(m, p, "mean") - bo.arr(m, q, "mean")
            y[m] = dict(old=bo.diff(m, p, q, "mean"), new=bn.diff(m, p, q, "mean"),
                        change=Boot.ci(np.nanmean(a - b), np.nanmean((a - b)[bn.idx], 1)))
            orows.append(dict(item=f"{p}-{q}", metric=m, old=y[m]["old"][0], new=y[m]["new"][0], delta=y[m]["change"][0],
                              delta_low=y[m]["change"][1], delta_high=y[m]["change"][2]))
        summary["gaps"][f"{p}-{q}"] = y
        d = lambda m: 3 if m.startswith("kl") else 2
        t_gap.append([f"{NAME[p]} − {NAME[q]}"] + [f"{y[m]['old'][0]:+.{d(m)}f} → {y[m]['new'][0]:+.{d(m)}f} "
                                                   f"({f(y[m]['change'], d(m))})" for m in ("em", "f1", "kl_rest")])
    tables["gaps"] = md(["差距", "EM 舊→新 (變化)", "F1", "KL 排除第1位"], t_gap)
    tables["decision"] = md(["條件", "成立"], [[k, "是" if v else "否"] for k, v in
                                              list(summary["decision"]["stop"].items()) + list(summary["decision"]["go"].items())])
    return summary, tables, pd.DataFrame(mrows), pd.DataFrame(prows), pd.DataFrame(brows), pd.DataFrame(orows)


def gpu_usage(secs):
    c = json.load(open(os.path.join(OUT, "clock.json")))
    workers = [dict(w, minutes=((w["end"] or c["end"]) - w["start"]) / 60) for w in c["workers"]]
    return dict(wall_minutes=(c["end"] - c["start"]) / 60, limit_minutes=20,
                gpu_minutes_process=sum(w["minutes"] for w in workers), article_minutes=sum(secs) / 60,
                gpus_used=len({w["gpu"] for w in workers}), plan=json.load(open(os.path.join(OUT, "n.json"))),
                workers=[dict(mode=w["mode"], minutes=round(w["minutes"], 2), rc=w["rc"]) for w in workers])


def main():
    os.makedirs(RES, exist_ok=True)
    ids = finished_prefix()
    df, checks, secs = load_rows(ids)
    summary, tables, methods, paired, buckets, old_new = analyse(df, checks, secs)
    summary["gpu"] = gpu_usage(secs)
    summary["article_ids"] = ids
    df.to_csv(os.path.join(RES, "per_question.csv"), index=False, float_format="%.6g")
    for name, x in (("methods", methods), ("paired", paired), ("buckets", buckets), ("old_new", old_new)):
        x.to_csv(os.path.join(RES, name + ".csv"), index=False, float_format="%.6g")
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    json.dump(summary["gpu"], open(os.path.join(RES, "gpu_usage.json"), "w"), indent=1)
    with open(os.path.join(RES, "tables.md"), "w") as fh:
        for k, v in tables.items():
            fh.write(f"<!-- {k} -->\n{v}\n\n")
    print("n", len(ids), "checks", checks)
    print("gpu", summary["gpu"])
    for k, v in tables.items():
        print(f"\n== {k}\n{v}")
    print("\ndecision", summary["decision"])
    print("short", json.dumps(summary["short"], indent=1))


def report():
    parts = re.split(r"<!-- (\w+) -->\n", open(os.path.join(RES, "tables.md")).read())
    tables = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2])}
    text = open(os.path.join(HERE, "report_template.md")).read()
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: tables[m.group(1)], text)
    open(os.path.join(HERE, "RESULT_SINGLE_PASS.md"), "w").write(text)


# ------------------------------------------------------------------------------------------------ self-test
def selftest():
    rng = np.random.default_rng(1)

    def fake(off):
        rows = []
        for art in range(60):
            base = rng.random(4)
            for q in range(4):
                for s in SEEDS:
                    for n in METHODS:
                        em, kl = off[n]
                        rows.append(dict(article=art, seed=s, method=n, em=base[q] + em, f1=base[q] + em, kl_all=kl,
                                         kl_rest=np.nan if q == 0 else kl))
        b = Boot(pd.DataFrame(rows))
        return {(p, q): b.compare(p, q) for p, q in PAIRS}

    go = dict(exact=(0, 0), u2=(-.08, .3), u4=(0, .02), static=(-.04, .2), dynamic=(0, .1), local=(0, .1))
    c = fake(go)
    d = c["local", "static"]["mean"]
    assert np.allclose(d["em"], 4) and np.allclose(d["kl_rest_rel"], -.5), d  # pairing is exact
    assert c["u2", "exact"]["mean"]["kl_rest_rel"] is None
    assert decide(c)["label"] == "GO", decide(c)
    assert decide(fake(dict(go, u2=(0, .01))))["label"] == "STOP"  # S1
    assert decide(fake(dict(go, static=(0, .1))))["label"] == "STOP"  # S2
    assert decide(fake(dict(go, local=(-.03, .1))))["label"] == "STOP"  # S3
    assert decide(fake(dict(go, dynamic=(-.04, .2), local=(-.04, .2))))["label"] == "INCONCLUSIVE"  # no gain over static
    assert [bucket(n) for n in (1, 2, 3, 5, 6, 10, 11)] == ["1", "2", "3-5", "3-5", "6-10", "6-10", "11+"]
    print("selftest passed")


if __name__ == "__main__":
    dict(selftest=selftest, report=report).get(sys.argv[1] if sys.argv[1:] else "", main)()
