"""CPU only (PLAN.md sections 5-7).  Written before any result of this study was read.
eaanalyze.py selftest   pairing and verdict rules on synthetic data
eaanalyze.py screen     dev-128 point estimates -> work/expand.json (also called by ealaunch.py)
eaanalyze.py            everything -> results/{summary.json,per_question.csv,methods.csv,paired.csv,layers.csv,
                        layer_questions.json,memory.json}"""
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
SEEDS = (4242, 777)
CAND = ("C", "E4", "E8", "E16")
NBOOT = 10000
CUM = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)


# ------------------------------------------------------------------------------------------------ statistics
def arrays(df):
    """per-question rows -> {(method, view): {metric: (articles,)}}, articles in sorted order; views: seeds and 'mean'"""
    g = df.groupby(["method", "seed", "article"], sort=True)[["em", "f1", "kl"]].mean()
    arts = np.sort(df.article.unique())
    out = {}
    for m in df.method.unique():
        for s in SEEDS:
            x = g.loc[m, s]
            assert (x.index.to_numpy() == arts).all(), (m, s, "articles not aligned")
            out[m, str(s)] = {k: x[k].to_numpy() * (1 if k == "kl" else 100) for k in ("em", "f1", "kl")}
        out[m, "mean"] = {k: np.mean([out[m, str(s)][k] for s in SEEDS], 0) for k in ("em", "f1", "kl")}
    return out


def draws(n):
    return np.random.default_rng(0).integers(0, n, (NBOOT, n))


def ci(point, reps):
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return [float(point), float(lo), float(hi)]


def compare(arr, idx, p, q, view):
    out = {}
    for k in ("em", "f1", "kl"):
        d = arr[p, view][k] - arr[q, view][k]
        out[k] = ci(d.mean(), d[idx].mean(1))
    a, b = arr[p, view]["kl"], arr[q, view]["kl"]
    out["kl_rel"] = ci(a.mean() / b.mean() - 1, a[idx].mean(1) / b[idx].mean(1) - 1)  # relative KL increase of p over q
    return out


def verdict(vs_b, vs_a):
    """vs_x[view] = compare(candidate, x); the rules of PLAN.md section 6"""
    b, a = vs_b["mean"], vs_a["mean"]
    point = {"EM - B >= -1": b["em"][0] >= -1, "F1 - B >= -1": b["f1"][0] >= -1, "KL increase vs B <= 25%": b["kl_rel"][0] <= .25,
             "EM - A > 0": a["em"][0] > 0, "F1 - A > 0": a["f1"][0] > 0, "KL reduction vs A >= 20%": a["kl_rel"][0] <= -.20}
    flip = any(vs_a[str(s)][k][0] <= -1 for s in SEEDS for k in ("em", "f1"))
    point["no seed flip vs A"] = not flip
    point = {k: bool(v) for k, v in point.items()}
    sure = (b["em"][1] > -1 and b["f1"][1] > -1 and b["kl_rel"][2] < .25 and a["em"][1] > 0 and a["f1"][1] > 0)
    fail = (b["em"][2] < -1 or b["f1"][2] < -1 or b["kl_rel"][1] > .25 or a["em"][2] <= 0 or a["f1"][2] <= 0)
    ok = all(point.values())
    label = "PASS" if ok and sure else "FAIL" if fail else "INCONCLUSIVE"
    return dict(point=point, point_pass=ok, label=label)


# ------------------------------------------------------------------------------------------------ loading
def ready(src, ids):
    """the finished prefix of `ids` (PLAN.md section 8)"""
    n = 0
    while n < len(ids) and os.path.exists(os.path.join(OUT, src, f"{ids[n]}.pt")):
        n += 1
    return list(ids[:n])


def article_sets():
    dev = json.load(open(os.path.join(HERE, "dev128.json")))
    rest = [i for i in range(512) if i not in set(dev)]
    return dict(calib=ready("calib", range(64)), dev=ready("test", dev), rest=ready("test", rest))


def load(sets):
    import torch
    sys.path[:0] = [os.path.join(ROOT, "src"), HERE]
    sys.dont_write_bytecode = True
    runs = {name: {i: torch.load(os.path.join(OUT, "calib" if name == "calib" else "test", f"{i}.pt"), weights_only=False)
                   for i in ids} for name, ids in sets.items()}
    data = {n: torch.load(os.path.join(ROOT, "work", n + ".pt"), weights_only=False) for n in ("calib", "test")}
    return runs, data


def rows_of(runs, data):
    import torch
    from transformers import AutoTokenizer
    import worker as W
    from data import MODEL_PATH
    from export import kv_bytes
    import ealib as L
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"]) + 1
    rows = []
    for name, rs in runs.items():
        src = "calib" if name == "calib" else "test"
        for i, r in rs.items():
            a, na, B = data[src][i], r["na"], r["B"]
            old = None
            if src == "test":
                old = (torch.load(os.path.join(ROOT, "work", "test", f"{i}.pt"), weights_only=False),
                       torch.load(os.path.join(ROOT, "explore_budget", "work", "xtest", f"{i}.pt"), weights_only=False))
            for seed in SEEDS:
                for qi, q in enumerate(a["questions"]):
                    x = r["seed"][seed][qi]
                    lq = x["lq"]
                    base = lambda res: dict(set=name, article=i, question=qi, seed=seed, em=res["em"], f1=res["f1"],
                                            kl=res["kl"], gold_top1=res["gold"], prediction=res["pred"])
                    for n, res in x["res"].items():
                        s = res["stats"]
                        method = "B" if n == "D" else n
                        cells = int(s["cells"].sum())
                        meta = {"A": 0, "C": r["meta"]["local"]}.get(method, r["meta"]["shared"])
                        bytes_ = kv_bytes(na, cells / 512, lq, ntok(res["pred"]), "mixed") - math.ceil(na / 32) / 8 + meta
                        dyn = x["res"]["D"]["stats"]["cells"].sum()
                        rows.append(dict(base(res), method=method, cells=cells, kv_bytes=bytes_, metadata_bytes=meta,
                                         cover_k=float(s["cover_k"].mean()), cover_v=float(s["cover_v"].mean()),
                                         overlap_b=float(s["shared"].sum() / dyn),
                                         layers_needed=dict(A=0, B=32, C=1, E4=4, E8=8, E16=16)[method]))
                    if old:  # quality references only
                        refs = old[0]["q"][qi]["res"] if seed == 4242 else old[1]["q"][qi]["res2"]
                        for n, kind in (("U4", "u4"), ("U2", "u2")):
                            rows.append(dict(base(refs[n]), method=n,
                                             kv_bytes=kv_bytes(na, na, lq, ntok(refs[n]["pred"]), kind)))
    return pd.DataFrame(rows)


def screen():
    """PLAN.md section 3 step 4: expand to 512 only if a candidate passes every point-estimate threshold on dev-128"""
    import torch
    sets = article_sets()
    assert len(sets["dev"]) == 128, len(sets["dev"])
    rows = []
    for i in sets["dev"]:
        r = torch.load(os.path.join(OUT, "test", f"{i}.pt"), weights_only=False)
        for seed in SEEDS:
            for x in r["seed"][seed]:
                for n, res in x["res"].items():
                    rows.append(dict(article=i, seed=seed, method="B" if n == "D" else n, em=res["em"], f1=res["f1"],
                                     kl=res["kl"]))
    arr, idx = arrays(pd.DataFrame(rows)), draws(128)
    views = [str(s) for s in SEEDS] + ["mean"]
    out = {m: verdict({v: compare(arr, idx, m, "B", v) for v in views}, {v: compare(arr, idx, m, "A", v) for v in views})
           for m in CAND}
    info = dict(expand=any(x["point_pass"] for x in out.values()), dev128=out)
    p = os.path.join(OUT, "expand.json")
    json.dump(info, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)
    return info


# ------------------------------------------------------------------------------------------------ layer analysis
def ranks(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def layer_analysis(runs, data):
    """from the saved per-layer chunk scores; no model inference.  Scores do not depend on the rotation seed."""
    import torch
    import ealib as L
    rows, cross = [], []
    for name in ("calib", "dev"):
        src = "calib" if name == "calib" else "test"
        for i, r in runs[name].items():
            a, na, B = data[src][i], r["na"], r["B"]
            nk = L.n_k(B)
            scores = [x["scores"].double() for x in r["seed"][SEEDS[0]]]

            def sets_of(score):
                o = L.order_from_scores(score, na)
                k, v = set(o[:nk].tolist()), set(o[:2 * B - nk].tolist())
                return k, v, {p // 32 for p in k}

            for qi, q in enumerate(a["questions"]):
                sc, ans = scores[qi], q["ans_tok"]
                full = sc.sum(0)
                fk, fv, fc = sets_of(full)
                for kind, n, s in ([("cumulative", n, sc[:n].sum(0)) for n in CUM] +
                                   [("single", l, sc[l]) for l in range(32)]):
                    k, v, c = sets_of(s)
                    rows.append(dict(set=name, article=i, question=qi, kind=kind, layers=n,
                                     cell_overlap=(len(k & fk) + len(v & fv)) / (2 * B), chunk_overlap=len(c & fc) / len(fc),
                                     spearman=spearman(s.numpy(), full.numpy()),
                                     cover_k=sum(t in k for t in ans) / len(ans), cover_v=sum(t in v for t in ans) / len(ans),
                                     chance_k=nk / (na - 1), chance_v=(2 * B - nk) / (na - 1)))
            for l in range(32):  # does the ranking of a layer change with the question?
                same = np.mean([spearman(scores[x][l].numpy(), scores[y][l].numpy()) for x, y in ((0, 1), (2, 3))])
                diff = np.mean([spearman(scores[x][l].numpy(), scores[y][l].numpy()) for x in (0, 1) for y in (2, 3)])
                cross.append(dict(set=name, article=i, layer=l, same_paragraph=same, other_paragraph=diff))
    return pd.DataFrame(rows), pd.DataFrame(cross)


# ------------------------------------------------------------------------------------------------ memory
def memory(runs, df):
    """theoretical only (PLAN.md): nothing here was measured; the evaluator compresses after the whole exact prefill"""
    na = float(np.mean([r["na"] for rs in runs.values() for r in rs.values()]))
    mib = 2 ** 20
    full = na * 8 * 128 * 2 * 2 / mib  # one layer, K and V, bf16
    size = df.groupby("method").kv_bytes.mean() / mib
    meta = df.groupby("method").metadata_bytes.mean()
    out = dict(article_tokens=na, full_layer_mib=full, methods={})
    for m, n, compressed, probe in (("U4", 0, size["U4"], 0), ("B", 32, size["B"], 32), ("C", 1, size["C"], 32),
                                    ("E4", 4, size["E4"], 4), ("E8", 8, size["E8"], 8), ("E16", 16, size["E16"], 16)):
        per_layer = compressed / 32
        held = max(n, 1) * full
        # online order: keep max(n,1) exact layers, then compress layer by layer as the joint forward goes on
        peak = 32 * full if m == "B" else max(held, 31 * per_layer + full)
        out["methods"][m] = dict(final_kv_mib=float(compressed), full_precision_kv_held_mib=float(held),
                                 peak_kv_mib=float(peak), saved_vs_all32_mib=float(32 * full - held),
                                 metadata_bytes=float(meta.get(m, 0) if m != "U4" else 0),
                                 attention_layers_computed=probe,
                                 chunk_score_buffer_bytes=0 if m == "U4" else
                                 4 * math.ceil(na / 32) * (32 if m == "C" else 1))
    return out


# ------------------------------------------------------------------------------------------------ self-test
def selftest():
    rng = np.random.default_rng(1)
    rows = []
    for art in range(60):
        base = rng.random(4)
        for q in range(4):
            for s in SEEDS:
                for m, off, kl in (("A", -.05, .2), ("B", 0., .1), ("C", 0., .11), ("E4", -.04, .2)):
                    rows.append(dict(article=art, seed=s, method=m, em=base[q] + off, f1=base[q] + off, kl=kl))
    arr, idx = arrays(pd.DataFrame(rows)), draws(60)
    views = [str(s) for s in SEEDS] + ["mean"]
    v = {m: verdict({x: compare(arr, idx, m, "B", x) for x in views}, {x: compare(arr, idx, m, "A", x) for x in views})
         for m in ("C", "E4")}
    d = compare(arr, idx, "C", "A", "mean")
    assert np.allclose(d["em"], 5) and np.allclose(d["kl_rel"], -.45), d  # pairing is exact
    assert v["C"]["label"] == "PASS" and v["E4"]["label"] == "FAIL", v
    assert spearman(np.arange(9.), np.arange(9.) ** 3) > .999
    print("selftest passed")


# ------------------------------------------------------------------------------------------------ main
def main():
    os.makedirs(RES, exist_ok=True)
    sets = article_sets()
    runs, data = load(sets)
    df = rows_of(runs, data)
    df.to_csv(os.path.join(RES, "per_question.csv"), index=False, float_format="%.6g")

    groups = dict(calib=df[df.set == "calib"], dev128=df[df.set == "dev"])
    if sets["rest"]:
        groups["test%d" % (len(sets["dev"]) + len(sets["rest"]))] = df[df.set != "calib"]
    views = [str(s) for s in SEEDS] + ["mean"]
    summary = dict(n={g: int(x.article.nunique()) for g, x in groups.items()}, sets={}, checks={})
    with open(os.path.join(RES, "methods.csv"), "w", newline="") as fm, open(os.path.join(RES, "paired.csv"), "w", newline="") as fp:
        wm, wp = csv.writer(fm), csv.writer(fp)
        wm.writerow(["set", "method", "view", "metric", "value", "ci_low", "ci_high"])
        wp.writerow(["set", "comparison", "view", "metric", "diff", "ci_low", "ci_high"])
        for g, x in groups.items():
            arr, idx = arrays(x), draws(x.article.nunique())
            present = [m for m in ("A", "B", *CAND, "U4", "U2") if m in set(x.method)]
            table = {m: {v: {k: ci(arr[m, v][k].mean(), arr[m, v][k][idx].mean(1)) for k in ("em", "f1", "kl")}
                         for v in views} for m in present}
            diffs = {f"{p}-{q}": {v: compare(arr, idx, p, q, v) for v in views}
                     for q in ("B", "A") for p in (*CAND, *(("B",) if q == "A" else ()))}
            verdicts = {m: verdict(diffs[f"{m}-B"], diffs[f"{m}-A"]) for m in CAND}
            extra = x[x.method.isin(["A", "B", *CAND])].groupby("method")[
                ["kv_bytes", "metadata_bytes", "cells", "cover_k", "cover_v", "overlap_b"]].mean()
            summary["sets"][g] = dict(table=table, diffs=diffs, verdicts=verdicts, alloc=extra.to_dict("index"))
            for m, y in table.items():
                for v, z in y.items():
                    for k, val in z.items():
                        wm.writerow([g, m, v, k, *(round(t, 6) for t in val)])
            for c, z in diffs.items():
                for v, e in z.items():
                    for k, val in e.items():
                        wp.writerow([g, c, v, k, *(round(t, 6) for t in val)])

    qs = [q for rs in runs.values() for r in rs.values() for s in SEEDS for q in r["seed"][s]]
    summary["checks"] = dict(
        question_seed_pairs=len(qs), e32_cells_differ=int(sum(q["e32_cells_differ"] for q in qs)),
        pred_differ={n: int(sum(q["repro"][n]["pred_differ"] for q in qs)) for n in ("A", "D")},
        max_kl_diff={n: float(max(q["repro"][n]["kl_diff"] for q in qs)) for n in ("A", "D")},
        peak_gpu_gib=max(r["peak_gib"] for rs in runs.values() for r in rs.values()),
        gpu_minutes_articles=sum(r["seconds"] for rs in runs.values() for r in rs.values()) / 60)

    # per-layer allocation statistics of the candidates that were actually run
    per_layer = {}
    for g in ("calib", "dev"):
        for m in ("A", "D", *CAND):
            st = [q["res"][m]["stats"] for r in runs[g].values() for s in SEEDS for q in r["seed"][s]]
            dyn = [q["res"]["D"]["stats"] for r in runs[g].values() for s in SEEDS for q in r["seed"][s]]
            per_layer.setdefault(g, {})["B" if m == "D" else m] = dict(
                cover_k=np.mean([x["cover_k"].numpy() for x in st], 0).tolist(),
                cover_v=np.mean([x["cover_v"].numpy() for x in st], 0).tolist(),
                overlap_b=np.mean([(x["shared"] / y["cells"]).numpy() for x, y in zip(st, dyn)], 0).tolist())
    summary["per_layer_alloc"] = per_layer

    lq, cross = layer_analysis(runs, data)
    art = lq.groupby(["kind", "layers", "article"])[
        ["cell_overlap", "chunk_overlap", "spearman", "cover_k", "cover_v", "chance_k", "chance_v"]].mean()
    table = art.groupby(["kind", "layers"]).mean()
    table = table.join(cross.groupby("layer")[["same_paragraph", "other_paragraph"]].mean().assign(kind="single")
                       .set_index("kind", append=True).reorder_levels([1, 0]).rename_axis(["kind", "layers"]))
    table.to_csv(os.path.join(RES, "layers.csv"), float_format="%.5f")
    summary["layer_analysis_articles"] = int(lq.groupby(["set", "article"]).ngroups)
    json.dump(memory(runs, df), open(os.path.join(RES, "memory.json"), "w"), indent=1)
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)

    print("n", summary["n"], "\nchecks", summary["checks"])
    for g, s in summary["sets"].items():
        print(f"\n== {g}")
        for m, t in s["table"].items():
            print(f"  {m:4s}", " ".join(f"{t['mean'][k][0]:.3f}" for k in ("em", "f1", "kl")), "|",
                  " / ".join(f"{t[str(x)]['em'][0]:.2f},{t[str(x)]['f1'][0]:.2f},{t[str(x)]['kl'][0]:.3f}" for x in SEEDS))
        for c, z in s["diffs"].items():
            for v in views:
                print(f"  {c:6s} {v:5s}", "  ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in z[v].items()))
        for m, v in s["verdicts"].items():
            print("  verdict", m, v["label"], "point_pass", v["point_pass"], [k for k, ok in v["point"].items() if not ok])
        print(pd.DataFrame(s["alloc"]).T.round(4).to_string())
    print(table.round(3).to_string())
    print(json.dumps(memory(runs, df), indent=1))


if __name__ == "__main__":
    dict(selftest=selftest, screen=screen).get(sys.argv[1] if sys.argv[1:] else "", main)()
