"""CPU only (PLAN.md sections 6-8).  Written before any quality number of this study was read.
lcanalyze.py selftest   decision rules and pairing on synthetic data
lcanalyze.py            -> results/{per_question,methods,paired,did,recovery,kv,attention,subsets}.csv, summary.json,
                           gpu_usage.json, tables.md, fig_quality.png, fig_bytes.png"""
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
RES = os.path.join(HERE, "results")
SEEDS = (4242, 777)
VIEWS = ("mean", "4242", "777")
METHODS = ("exact", "u2", "u4", "static", "local")
NAME = dict(exact="Exact", u2="Uniform 2-bit", u4="Uniform 4-bit", static="Static HeadKV", local="Layer-local D")
PAIRS = (("u2", "u4"), ("u2", "exact"), ("static", "u2"), ("local", "u2"), ("local", "static"), ("local", "u4"),
         ("local", "exact"))
CTX = ("4k", "16k", "4k_b1")  # 4k = saved Stage 1.5 (batch 6, primary); 4k_b1 = this code, batch 1 (sensitivity)
PCT = ("em", "f1", "agree", "broke", "fixed")
NBOOT = 10000
L, V = 32, 2048


# ------------------------------------------------------------------------------------------------ statistics
class Boot:
    """article is the resampling unit; all contexts share the article order and the resampled indices"""

    def __init__(self, df):
        self.df, self.articles = df, np.sort(df[df.context == "16k"].article.unique())
        n = len(self.articles)
        self.idx = np.random.default_rng(0).integers(0, n, (NBOOT, n))
        self.cache = {}

    def arr(self, ctx, metric, method, view):
        key = ctx, metric, method, view
        if key not in self.cache:
            x = self.df[(self.df.context == ctx) & (self.df.method == method)]
            if view != "mean":
                x = x[x.seed == int(view)]
            s = x.groupby("article")[metric].mean().reindex(self.articles)
            self.cache[key] = s.to_numpy(float) * (100 if metric in PCT else 1)
        return self.cache[key]

    @staticmethod
    def ci(point, reps):
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
        return [float(point), float(lo), float(hi)]

    def stat(self, d):
        return self.ci(np.nanmean(d), np.nanmean(d[self.idx], 1))

    def diff(self, ctx, metric, p, q, view):
        return self.stat(self.arr(ctx, metric, p, view) - self.arr(ctx, metric, q, view))

    def rel_reps(self, ctx, metric, p, q, view):
        a, b = self.arr(ctx, metric, p, view), self.arr(ctx, metric, q, view)
        if not np.nanmean(b) > 1e-12:
            return None
        return (np.nanmean(a) / np.nanmean(b) - 1,
                np.nanmean(a[self.idx], 1) / np.nanmean(b[self.idx], 1) - 1)

    def rel(self, ctx, metric, p, q, view):
        r = self.rel_reps(ctx, metric, p, q, view)
        return None if r is None else self.ci(*r)

    def ratio(self, ctx, num, den, method):
        """sum(num) / sum(den) over articles, both seeds"""
        x = self.df[(self.df.context == ctx) & (self.df.method == method)]
        g = x.groupby("article")[[num, den]].sum().reindex(self.articles).to_numpy(float)
        s = g[self.idx].sum(1)
        return self.ci(100 * g[:, 0].sum() / g[:, 1].sum(), 100 * s[:, 0] / s[:, 1])

    def recovery(self, ctx, m, view):
        gap, rec = self.diff(ctx, m, "u4", "u2", view), self.diff(ctx, m, "local", "u2", view)
        usable = gap[0] >= 1 and gap[1] > 0
        a = self.arr(ctx, m, "local", view) - self.arr(ctx, m, "u2", view)
        b = self.arr(ctx, m, "u4", view) - self.arr(ctx, m, "u2", view)
        half = self.stat(a - .5 * b)
        return dict(gap=gap, recovered=rec, half=half, usable=bool(usable),
                    recovery=float(rec[0] / gap[0]) if gap[0] > 0 else None)


def decide(b, saving, ctx="16k"):
    """PLAN.md section 8"""
    d = lambda m, p, q, v="mean": b.diff(ctx, m, p, q, v)
    rec = {m: b.recovery(ctx, m, "mean") for m in ("em", "f1")}
    cond, chain = {}, {}
    for m in ("em", "f1"):
        gap, ls = rec[m]["gap"], d(m, "local", "static")
        c = {"C1 u4-u2 >= 3": gap[0] >= 3,
             "C2 recovery >= 50%": gap[0] >= 3 and rec[m]["recovery"] >= .5,
             "C3 local-static >= 1.5": ls[0] >= 1.5,
             "C6 both seeds local>u2 and local>static": all(d(m, "local", q, str(s))[0] > 0
                                                             for s in SEEDS for q in ("u2", "static")),
             "CI u4-u2 > 0": gap[1] > 0, "CI local-u2 > 0": rec[m]["recovered"][1] > 0, "CI local-static > 0": ls[1] > 0}
        cond[m] = {k: bool(v) for k, v in c.items()}
    c4 = bool(all(d(m, "local", "u4")[0] >= -1 for m in ("em", "f1")))
    c5 = bool(saving >= .40)
    for m, other in (("em", "f1"), ("f1", "em")):
        no_contra = d(other, "local", "u2")[0] > -1 and d(other, "local", "static")[0] > -1
        chain[m] = bool(all(cond[m].values()) and c4 and c5 and no_contra)
    s1 = all(rec[m]["gap"][0] < 3 and rec[m]["gap"][2] < 3 for m in ("em", "f1"))
    s2 = all(d(m, "static", "u4")[0] >= -1 and d(m, "local", "static")[2] < 1.5 for m in ("em", "f1"))
    lossy = [m for m in ("em", "f1") if cond[m]["C1 u4-u2 >= 3"]]
    s3 = bool(lossy) and all(rec[m]["half"][2] < 0 for m in lossy)
    stop = {"S1 uniform 2-bit enough": bool(s1), "S2 static enough": bool(s2), "S3 local cannot recover": bool(s3)}
    label = "STOP" if any(stop.values()) else "GO" if any(chain.values()) else "INCONCLUSIVE"
    return dict(label=label, stop=stop, conditions=cond, C4=c4, C5=c5, saving=float(saving), chain=chain)


# ------------------------------------------------------------------------------------------------ loading
def kv_parts(method, na, lq, gen, cells, meta_local):
    """bytes of one request (export.kv_bytes formula, split)"""
    T = na + lq + gen
    if method == "exact":
        code, scale, bos, meta, index = T * L * V * 2, 0, 0, 0, 0
    else:
        b = cells / 512
        code = (b * 4 + (na - b) * 2 + (lq + gen) * 4) * V * L / 8
        scale, bos = T * L * 16 * 2, V * L * 2 - V * L * 2 / 8
        meta, index = (meta_local, 64 * 2) if method == "local" else (0, 0)
    total = code + scale + bos + meta
    return dict(code_bytes=code, scale_bytes=scale, bos_bytes=bos, meta_bytes=meta, index_bytes=index, padding_bytes=0,
                kv_bytes=total, bits_per_elem=total * 8 / (T * L * V),
                peak_bytes=total if method == "exact" else total * (L - 1) / L + na * V * 2)


def one_article(r, context, index):
    rows = []
    for seed in SEEDS:
        for qi, x in enumerate(r["seed"][seed]):
            ex = x["res"]["exact"]
            for n in METHODS:
                y = x["res"][n]
                cells = dict(exact=None, u2=0, u4=r["na"] * 512).get(n, y.get("cells"))
                meta = r["meta_local"] if "meta_local" in r else r["meta"]["local"]
                rows.append(dict(context=context, article=index, question=qi, seed=seed, method=n, na=r["na"],
                                 em=y["em"], f1=y["f1"], pred=y["pred"],
                                 kl=float(np.mean(y["kl"][1:])) if len(y["kl"]) > 1 else np.nan,
                                 agree=float(y["pred"] == ex["pred"]), exact_right=float(ex["em"] == 1),
                                 kept=float(ex["em"] == 1 and y["em"] == 1), broke=float(ex["em"] == 1 and y["em"] != 1),
                                 fixed=float(ex["em"] != 1 and y["em"] == 1), gen_tokens=len(y["toks"]), cells=cells,
                                 **kv_parts(n, r["na"], x["lq"], len(y["toks"]) + 1, cells, meta)))
    return rows


def paths(context, i):
    d = dict(k4=os.path.join(ROOT, "single_pass_check", "work", "run"))
    return os.path.join({"4k": d["k4"], "16k": os.path.join(OUT, "run16k"), "4k_b1": os.path.join(OUT, "run4k")}[context],
                        f"{i}.pt")


def load():
    import pandas as pd
    import torch
    long = torch.load(os.path.join(OUT, "long16k.pt"), weights_only=False)
    n = json.load(open(os.path.join(OUT, "n.json")))["n"]
    ids = []
    for a in long[:n]:
        if not os.path.exists(paths("16k", a["index"])):
            break
        ids.append(a["index"])
    have = {c: [i for i in ids if os.path.exists(paths(c, i))] for c in CTX}
    rows, secs, peak = [], {}, {}
    for c in CTX:
        for i in have[c]:
            r = torch.load(paths(c, i), weights_only=False)
            rows += one_article(r, c, i)
            secs[c] = secs.get(c, 0) + r["seconds"]
            peak[c] = max(peak.get(c, 0), r["peak_gib"])
    return pd.DataFrame(rows), ids, have, long, secs, peak


# ------------------------------------------------------------------------------------------------ attention (CPU)
def attention_table(ids, long):
    import pandas as pd
    import torch
    sys.path[:0] = [os.path.join(ROOT, d) for d in ("early_attention", "strong_static", "src")]
    sys.dont_write_bytecode = True
    import ealib as EL
    import sslib as S
    short = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    tabs = torch.load(os.path.join(ROOT, "dynamic_refinement", "work", "tables.pt"), weights_only=False)
    by_index = {a["index"]: a for a in long}
    jac = lambda a, b: float((a & b).sum()) / float((a | b).sum())
    rows = []
    for i in ids:
        for c in ("4k", "16k"):
            a = short[i] if c == "4k" else by_index[i]
            if c == "4k":
                r = torch.load(os.path.join(ROOT, "early_attention", "work", "test", f"{i}.pt"), weights_only=False)
                na = len(a["ids"])
            else:
                r = torch.load(paths("16k", i), weights_only=False)
                na = r["na"]
            B = round(0.05 * (na + max(len(q["ids"]) for q in a["questions"]))) - max(len(q["ids"]) for q in a["questions"])
            static = {s: S.mask("headkv:fisher", na, B, tabs["all"][si]) for si, s in enumerate(SEEDS)}
            chunk_sets, qrows = [], []
            for qi, q in enumerate(a["questions"]):
                scores = r["seed"][SEEDS[0]][qi]["scores"].float()
                m = EL.layer_local_mask(scores, B, na)
                ans = torch.tensor(q["ans_tok"])
                khi = m[:, 0, 0]  # (32, Na), head 0: all heads share the K positions
                p = scores / scores.sum(-1, keepdim=True)
                nc = p.shape[-1]
                top = max(1, math.ceil(.05 * nc))
                sets = torch.stack([khi[:, lo] | khi[:, min(lo + 1, na - 1)] for lo in range(0, na, 32)], 1)  # (32, nc)
                inter = (sets[:, None] & sets[None]).sum(-1).float()
                union = (sets[:, None] | sets[None]).sum(-1).float()
                off = ~torch.eye(32, dtype=torch.bool)
                chunk_sets.append(khi)
                qrows.append(dict(
                    context=c, article=i, question=qi, na=na, answer_rel_pos=q["ans_tok"][0] / na,
                    top5pct_share=float(p.topk(top, -1).values.sum(-1).mean()),
                    norm_entropy=float((-(p.clamp(min=1e-12).log() * p).sum(-1) / math.log(nc)).mean()),
                    cover_local_k=float(m[:, 0][..., ans].float().mean()),
                    cover_local_v=float(m[:, 1][..., ans].float().mean()),
                    cover_static_k=float(np.mean([static[s][:, 0][..., ans].float().mean() for s in SEEDS])),
                    cover_static_v=float(np.mean([static[s][:, 1][..., ans].float().mean() for s in SEEDS])),
                    k_position_fraction=float(khi.float().mean()),
                    layer_overlap_jaccard=float((inter / union)[off].mean())))
            for qi, row in enumerate(qrows):
                same = jac(chunk_sets[qi], chunk_sets[qi ^ 1])
                diff = np.mean([jac(chunk_sets[qi], chunk_sets[j]) for j in range(4) if j // 2 != qi // 2])
                rows.append(dict(row, overlap_same_paragraph=same, overlap_other_paragraph=float(diff)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ tables, figures
def f(x, d=2):
    return "–" if x is None else f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]"


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def figures():
    """reads results/summary.json only; needs matplotlib: ../work/figenv/bin/python lcanalyze.py figures"""
    methods = json.load(open(os.path.join(RES, "summary.json")))["methods"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, sub, grid = "#191919", "#666666", "#e6e6e6"
    colour = {"4k": "#257de0", "16k": "#f47230"}
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink, "xtick.color": sub,
                         "ytick.color": sub, "axes.edgecolor": grid, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, m in zip(axes, ("em", "f1")):
        for c, off, marker in (("4k", -.14, "o"), ("16k", .14, "s")):
            v = [methods[n][c]["mean"][m] for n in METHODS]
            x = np.arange(len(METHODS)) + off
            ax.errorbar(x, [p[0] for p in v], yerr=[[p[0] - p[1] for p in v], [p[2] - p[0] for p in v]], fmt=marker,
                        ms=7, lw=1.5, color=colour[c], label={"4k": "4K", "16k": "16K"}[c])
            for xx, p in zip(x, v):
                ax.annotate(f"{p[0]:.1f}", (xx, p[0]), textcoords="offset points", xytext=(off * 70, -3),
                            ha="right" if off < 0 else "left", fontsize=7.5, color=sub)
        ax.set_xticks(range(len(METHODS)), [NAME[n].replace(" ", "\n", 1) for n in METHODS])
        ax.set_xlim(-.6, len(METHODS) - .4)
        ax.set_title(f"{m.upper()} (mean of 2 seeds, 95% article bootstrap CI)", fontsize=9, loc="left")
        ax.yaxis.grid(True, color=grid)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="lower left")
    fig.savefig(os.path.join(RES, "fig_quality.png"), dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True, sharey="row")
    short = dict(exact="Exact", u2="U2", u4="U4", static="Static", local="Local")
    nudge = dict(exact=(-6, 7, "right"), u2=(-7, -12, "right"), u4=(6, 6, "left"), static=(2, -14, "left"),
                 local=(2, 8, "left"))
    for i, m in enumerate(("em", "f1")):
        for j, c in enumerate(("4k", "16k")):
            ax = axes[i, j]
            for n in METHODS:
                mib = methods[n][c]["kv_bytes"] / 2 ** 20
                p = methods[n][c]["mean"][m]
                ax.errorbar(mib, p[0], yerr=[[p[0] - p[1]], [p[2] - p[0]]], fmt="o", ms=7, lw=1.2, color=colour[c])
                dx, dy, ha = nudge[n]
                ax.annotate(f"{short[n]} {p[0]:.1f}", (mib, p[0]), textcoords="offset points", xytext=(dx, dy), ha=ha,
                            fontsize=8, color=ink)
            ax.set_xscale("log")
            ticks = [methods[n][c]["kv_bytes"] / 2 ** 20 for n in ("u2", "u4", "exact")]
            ax.set_xticks(ticks, [f"{t:.0f}" for t in ticks])
            ax.minorticks_off()
            ax.set_xlim(ticks[0] / 1.5, ticks[-1] * 1.25)
            ax.set_title(f"{'4K' if c == '4k' else '16K'} context: {m.upper()}", fontsize=9, loc="left")
            ax.yaxis.grid(True, color=grid)
            ax.set_axisbelow(True)
            if i:
                ax.set_xlabel("estimated KV MiB per request (log scale)")
    fig.savefig(os.path.join(RES, "fig_bytes.png"), dpi=170)
    plt.close(fig)


def gpu_usage(secs, peak, have):
    c = json.load(open(os.path.join(OUT, "clock.json")))
    end = c.get("end") or max(w["end"] or w["start"] for w in c["workers"])
    workers = [dict(mode=w["mode"], minutes=round(((w["end"] or end) - w["start"]) / 60, 2), rc=w["rc"]) for w in c["workers"]]
    return dict(wall_minutes=(end - c["start"]) / 60, limit_minutes=45, gpu_minutes_process=sum(w["minutes"] for w in workers),
                gpus_used=len({w["gpu"] for w in c["workers"]}), article_minutes={k: v / 60 for k, v in secs.items()},
                peak_gib=peak, articles_done={k: len(v) for k, v in have.items()},
                plan=json.load(open(os.path.join(OUT, "n.json"))), workers=workers)


# ------------------------------------------------------------------------------------------------ main
def main():
    import pandas as pd
    os.makedirs(RES, exist_ok=True)
    df, ids, have, long, secs, peak = load()
    b = Boot(df)
    ctxs = [c for c in CTX if len(have[c]) == len(ids)]
    summary = dict(n_articles=len(ids), article_ids=ids, contexts=ctxs, methods={}, paired={}, did={}, recovery={})
    tables = {}
    # ---- methods
    mrows = []
    for n in METHODS:
        summary["methods"][n] = {}
        for c in ctxs:
            x = df[(df.context == c) & (df.method == n)]
            out = {k: float(x[k].mean()) for k in ("kv_bytes", "code_bytes", "scale_bytes", "bos_bytes", "meta_bytes",
                                                   "index_bytes", "padding_bytes", "bits_per_elem", "peak_bytes",
                                                   "gen_tokens")}
            for v in VIEWS:
                val = {m: b.stat(b.arr(c, m, n, v)) for m in ("em", "f1", "kl", "agree", "broke", "fixed")}
                val["gen"] = float((x if v == "mean" else x[x.seed == int(v)]).gen_tokens.mean())
                out[v] = val
                for m in ("em", "f1", "kl", "agree", "broke", "fixed"):
                    mrows.append(dict(context=c, method=n, view=v, metric=m, value=val[m][0], ci_low=val[m][1],
                                      ci_high=val[m][2]))
                mrows.append(dict(context=c, method=n, view=v, metric="gen_tokens", value=val["gen"]))
            out["retention"] = b.ratio(c, "kept", "exact_right", n)
            mrows.append(dict(context=c, method=n, view="mean", metric="retention", value=out["retention"][0],
                              ci_low=out["retention"][1], ci_high=out["retention"][2]))
            summary["methods"][n][c] = out
    for c in ctxs:
        for v in VIEWS:
            tables[f"methods_{c}_{v}"] = md(
                ["方法", "EM", "F1", "KL", "與 Exact 一致 %", "Exact 答對保留率 %", "對→錯 %", "錯→對 %", "生成 token"],
                [[NAME[n]] + [f"{y[v][m][0]:.{4 if m == 'kl' else 2}f}" for m in ("em", "f1", "kl", "agree")]
                 + [f"{y['retention'][0]:.2f}" if v == "mean" else "–", f"{y[v]['broke'][0]:.2f}",
                    f"{y[v]['fixed'][0]:.2f}", f"{y[v]['gen']:.2f}"] for n in METHODS for y in [summary["methods"][n][c]]])
    # ---- capacity
    krows, crows = [], []
    for c in ("4k", "16k"):
        u2, u4 = (summary["methods"][n][c]["kv_bytes"] for n in ("u2", "u4"))
        for n in METHODS:
            y = summary["methods"][n][c]
            row = dict(context=c, method=n, save_vs_u4=1 - y["kv_bytes"] / u4, extra_vs_u2=y["kv_bytes"] / u2 - 1,
                       **{k: y[k] for k in ("code_bytes", "scale_bytes", "bos_bytes", "meta_bytes", "index_bytes",
                                            "padding_bytes", "kv_bytes", "peak_bytes", "bits_per_elem")})
            krows.append(row)
            crows.append([c.upper(), NAME[n]] + [f"{y[k] / 2 ** 20:.2f}" for k in ("code_bytes", "scale_bytes")]
                         + [f"{y['meta_bytes']:.0f}", f"{y['index_bytes']:.0f}", f"{y['kv_bytes'] / 2 ** 20:.1f}",
                            f"{y['peak_bytes'] / 2 ** 20:.1f}", f"{y['bits_per_elem']:.3f}",
                            f"{100 * row['save_vs_u4']:+.1f}%", f"{100 * row['extra_vs_u2']:+.1f}%"])
    tables["kv"] = md(["長度", "方法", "code MiB", "scale MiB", "metadata B", "其中 index B", "總 KV MiB", "理論峰值 MiB",
                       "bits/元素", "相對 4-bit 節省", "相對 2-bit 多用"], crows)
    # ---- paired
    prows = []
    for c in ctxs:
        for p, q in PAIRS:
            y = {}
            for v in VIEWS:
                y[v] = {m: b.diff(c, m, p, q, v) for m in ("em", "f1", "kl")}
                r = b.rel(c, "kl", p, q, v)
                y[v]["kl_rel_pct"] = None if r is None else [100 * t for t in r]
                for m, z in y[v].items():
                    if z is not None:
                        prows.append(dict(context=c, comparison=f"{p}-{q}", view=v, metric=m, diff=z[0], ci_low=z[1],
                                          ci_high=z[2]))
            summary["paired"].setdefault(c, {})[f"{p}-{q}"] = y
        for v in VIEWS:
            tables[f"paired_{c}_{v}"] = md(
                ["比較", "EM", "F1", "KL 絕對", "KL 相對 %"],
                [[f"{NAME[p]} − {NAME[q]}", f(y["em"]), f(y["f1"]), f(y["kl"], 4), f(y["kl_rel_pct"], 1)]
                 for p, q in PAIRS for y in [summary["paired"][c][f"{p}-{q}"][v]]])
    # ---- difference in differences
    drows, dtab = [], []
    for base in [c for c in ("4k", "4k_b1") if c in ctxs]:
        for p, q in (("local", "static"), ("local", "u2"), ("u4", "u2"), ("u2", "exact")):
            y = {}
            for v in VIEWS:
                y[v] = {m: b.stat((b.arr("16k", m, p, v) - b.arr("16k", m, q, v))
                                  - (b.arr(base, m, p, v) - b.arr(base, m, q, v))) for m in ("em", "f1", "kl")}
                r16, r4 = b.rel_reps("16k", "kl", p, q, v), b.rel_reps(base, "kl", p, q, v)
                y[v]["kl_rel_pct"] = (None if r16 is None or r4 is None else
                                      [100 * t for t in b.ci(r16[0] - r4[0], r16[1] - r4[1])])
                for m, z in y[v].items():
                    if z is not None:
                        drows.append(dict(base=base, comparison=f"{p}-{q}", view=v, metric=m, did=z[0], ci_low=z[1],
                                          ci_high=z[2]))
            summary["did"].setdefault(base, {})[f"{p}-{q}"] = y
            for v in VIEWS:
                dtab.append([base, f"{NAME[p]} − {NAME[q]}", v, f(y[v]["em"]), f(y[v]["f1"]), f(y[v]["kl"], 4),
                             f(y[v]["kl_rel_pct"], 1)])
    tables["did"] = md(["4K 基準", "差距", "seed", "EM (16K−4K)", "F1", "KL 絕對", "KL 相對（百分點）"], dtab)
    # ---- recovery
    rrows, rtab = [], []
    for c in ctxs:
        for m in ("em", "f1"):
            for v in VIEWS:
                r = b.recovery(c, m, v)
                summary["recovery"].setdefault(c, {}).setdefault(m, {})[v] = r
                rrows.append(dict(context=c, metric=m, view=v, u4_minus_u2=r["gap"][0], local_minus_u2=r["recovered"][0],
                                  recovery=r["recovery"], usable=r["usable"]))
                vals = [b.stat(b.arr(c, m, n, v))[0] for n in ("u2", "u4", "local")]
                rtab.append([c.upper(), m.upper(), v] + [f"{t:.2f}" for t in vals] + [f(r["gap"]), f(r["recovered"]),
                            "–" if r["recovery"] is None else f"{100 * r['recovery']:.0f}%" + ("" if r["usable"] else "（不適合解讀）")])
    tables["recovery"] = md(["長度", "指標", "seed", "U2", "U4", "Local", "U4−U2", "Local−U2", "Recovery"], rtab)
    # ---- decision
    saving = 1 - summary["methods"]["local"]["16k"]["kv_bytes"] / summary["methods"]["u4"]["16k"]["kv_bytes"]
    summary["decision"] = decide(b, saving)
    dec = summary["decision"]
    tables["decision"] = md(["條件（16K）", "EM", "F1"],
                            [[k, "是" if dec["conditions"]["em"][k] else "否", "是" if dec["conditions"]["f1"][k] else "否"]
                             for k in dec["conditions"]["em"]]
                            + [["C4 local−u4 ≥ −1（EM 與 F1）", "是" if dec["C4"] else "否", ""],
                               ["C5 容量節省 ≥ 40%", "是" if dec["C5"] else "否", f"{100 * saving:.1f}%"]]
                            + [[k, "成立" if v else "不成立", ""] for k, v in dec["stop"].items()]
                            + [["**判定**", dec["label"], ""]])
    # ---- attention and subsets
    att = attention_table(ids, long)
    att.to_csv(os.path.join(RES, "attention.csv"), index=False, float_format="%.6g")
    cols = ["top5pct_share", "norm_entropy", "k_position_fraction", "cover_local_k", "cover_local_v", "cover_static_k",
            "cover_static_v", "layer_overlap_jaccard", "overlap_same_paragraph", "overlap_other_paragraph"]
    g = att.groupby("context")[cols].mean()
    summary["attention"] = g.to_dict("index")
    tables["attention"] = md(["指標", "4K", "16K"], [[k, f"{g.loc['4k', k]:.3f}", f"{g.loc['16k', k]:.3f}"] for k in cols])
    srows, stab = [], []
    keys = ["article", "question"]
    for c in ("4k", "16k"):
        a = att[att.context == c].set_index(keys)
        sel = df[df.context == c].join(a[["answer_rel_pos", "top5pct_share", "cover_local_k"]], on=keys)
        med = a.top5pct_share.median()
        groups = [(f"答案四分位 {q + 1}", np.minimum((sel.answer_rel_pos * 4).astype(int), 3) == q) for q in range(4)]
        groups += [("attention 集中（高）", sel.top5pct_share > med), ("attention 集中（低）", sel.top5pct_share <= med),
                   ("Local K 覆蓋答案 ≥ 50% 層", sel.cover_local_k >= .5), ("Local K 覆蓋答案 < 50% 層", sel.cover_local_k < .5)]
        for label, mask in groups:
            w = sel[mask].pivot_table(index=["article", "question", "seed"], columns="method", values=["em", "f1", "kl"])
            row = dict(context=c, group=label, questions=len(w) // 2)
            for p, q in (("u2", "u4"), ("local", "u2"), ("local", "static")):
                for m in ("em", "f1", "kl"):
                    row[f"{p}-{q}_{m}"] = float((w[m][p] - w[m][q]).mean() * (100 if m != "kl" else 1))
            srows.append(row)
            stab.append([c.upper(), label, row["questions"]] + [f"{row[f'{p}-{q}_em']:+.2f} / {row[f'{p}-{q}_f1']:+.2f}"
                        for p, q in (("u2", "u4"), ("local", "u2"), ("local", "static"))])
    tables["subsets"] = md(["長度", "子集", "題數", "U2−U4 (EM/F1)", "Local−U2", "Local−Static"], stab)
    wl, wtab = {}, []
    for c in ("4k", "16k"):
        w = df[df.context == c].pivot_table(index=["article", "question", "seed"], columns="method", values="em")
        for q in ("u2", "static", "u4"):
            d = w["local"] - w[q]
            per = b.arr(c, "em", "local", "mean") - b.arr(c, "em", q, "mean")
            perf = b.arr(c, "f1", "local", "mean") - b.arr(c, "f1", q, "mean")
            loo = lambda x: [float(min((x.sum() - x) / (len(x) - 1))), float(max((x.sum() - x) / (len(x) - 1)))]
            wl[f"{c}:local-{q}"] = dict(win=int((d > 0).sum()), loss=int((d < 0).sum()), pairs=len(d), loo_em=loo(per),
                                        loo_f1=loo(perf))
            y = wl[f"{c}:local-{q}"]
            wtab.append([c.upper(), f"Local − {NAME[q]}", y["win"], y["loss"], y["pairs"],
                         f"[{y['loo_em'][0]:+.2f}, {y['loo_em'][1]:+.2f}]", f"[{y['loo_f1'][0]:+.2f}, {y['loo_f1'][1]:+.2f}]"])
    summary["win_loss"] = wl
    tables["winloss"] = md(["長度", "比較", "EM 贏", "EM 輸", "題×seed", "去掉一篇後 EM 差範圍", "F1 差範圍"], wtab)
    # ---- batch check, gpu
    if "4k_b1" in ctxs:
        a, c = (df[df.context == k].set_index(["article", "question", "seed", "method"]).sort_index() for k in ("4k", "4k_b1"))
        same = (a.pred == c.pred).groupby("method").mean()
        summary["batch_check"] = {n: dict(pred_same=float(same[n]),
                                          mean_abs_dkl=float((a.kl - c.kl).abs().groupby("method").mean()[n]))
                                  for n in METHODS}
        tables["batch"] = md(["方法", "4K batch 6 與 batch 1 預測相同 %", "逐題 |ΔKL| 平均"],
                             [[NAME[n], f"{100 * y['pred_same']:.1f}", f"{y['mean_abs_dkl']:.4f}"]
                              for n, y in summary["batch_check"].items()])
    summary["gpu"] = gpu_usage(secs, peak, have)
    df.to_csv(os.path.join(RES, "per_question.csv"), index=False, float_format="%.6g")
    for name, x in (("methods", mrows), ("paired", prows), ("did", drows), ("recovery", rrows), ("kv", krows),
                    ("subsets", srows)):
        pd.DataFrame(x).to_csv(os.path.join(RES, name + ".csv"), index=False, float_format="%.6g")
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    json.dump(summary["gpu"], open(os.path.join(RES, "gpu_usage.json"), "w"), indent=1)
    with open(os.path.join(RES, "tables.md"), "w") as fh:
        for k, v in tables.items():
            fh.write(f"<!-- {k} -->\n{v}\n\n")
    print("n", len(ids), "contexts", ctxs)
    print("gpu", summary["gpu"])


# ------------------------------------------------------------------------------------------------ self-test
def selftest():
    import pandas as pd
    rng = np.random.default_rng(1)

    def fake(em):
        rows = []
        for ctx, art, q, s, n in itertools.product(("4k", "16k"), range(40), range(4), SEEDS, METHODS):
            base = (art * 7 + q) % 5 / 10
            val = base + em[n]
            rows.append(dict(context=ctx, article=art, question=q, seed=s, method=n, em=val, f1=val, kl=.01 + rng.random() * 0))
        return Boot(pd.DataFrame(rows))

    go = dict(exact=.3, u2=.0, u4=.2, static=.1, local=.195)
    b = fake(go)
    assert np.allclose(b.diff("16k", "em", "local", "static", "mean"), 9.5), "pairing is exact"
    assert abs(b.recovery("16k", "em", "mean")["recovery"] - .975) < 1e-6
    assert decide(b, .46)["label"] == "GO", decide(b, .46)
    assert decide(b, .30)["label"] == "INCONCLUSIVE"  # capacity
    assert decide(fake(dict(go, u4=.01, local=.01, static=.0)), .46)["label"] == "STOP"  # S1
    assert decide(fake(dict(go, static=.2, local=.2)), .46)["label"] == "STOP"  # S2
    assert decide(fake(dict(go, local=.02, static=.0)), .46)["label"] == "STOP"  # S3
    assert decide(fake(dict(go, static=.185)), .46)["label"] == "INCONCLUSIVE"  # gain over static < 1.5
    p = kv_parts("local", 3700, 20, 10, 165 * 512, 1000)
    assert p["kv_bytes"] == p["code_bytes"] + p["scale_bytes"] + p["bos_bytes"] + 1000
    print("selftest passed")


if __name__ == "__main__":
    dict(selftest=selftest, figures=figures).get(sys.argv[1] if sys.argv[1:] else "", main)()
