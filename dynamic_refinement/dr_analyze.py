"""CPU only (PLAN.md sections 3 and 5).  Writes results/{summary.json,per_sample_test.csv,per_sample_calib.csv,
alloc.json} and prints a report."""
import csv
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
RES = os.path.join(HERE, "results")
sys.path[:0] = [HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "strong_static")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import worker as W  # noqa: E402

SEEDS = (4242, 777)
NEW = ["A", "B", "C", "D", "E", "F"]
STATIC = ["joint:full", "A", "B"]
DYN = ["Dyn", "C", "D", "E", "F"]
METHODS = ["U4", "U2", "SR", "joint:full", "A", "B", "Dyn", "C", "D", "E", "F"]
METRICS = ("em", "f1", "kl", "gold", "agree")
load = lambda d, i: torch.load(os.path.join(d, f"{i}.pt"), weights_only=False)


def prefix(d, n):
    i = 0
    while i < n and os.path.exists(os.path.join(d, f"{i}.pt")):
        i += 1
    return i


def main():
    os.makedirs(RES, exist_ok=True)
    n = prefix(os.path.join(OUT, "test"), 512)  # every method stops at the same prefix
    print("test articles used:", n)
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    new = [load(os.path.join(OUT, "test"), i) for i in range(n)]
    old = [load(os.path.join(ROOT, "explore_budget", "work", "xtest"), i) for i in range(n)]
    ss = [load(os.path.join(ROOT, "strong_static", "work", "test"), i) for i in range(n)]
    main_run = [load(os.path.join(ROOT, "work", "test"), i) for i in range(n)]
    data = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)[:n]
    # per-question KV byte estimate is identical for all 5 % methods (same cells); reuse the previous study's numbers
    bytes_old = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "strong_static", "results", "per_sample_test.csv"))):
        bytes_old[r["method"], int(r["article"]), int(r["question"]), int(r["seed"])] = float(r["kv_bytes_est"])

    # ---- reproduction of the reused arms (first NCHECK articles)
    saved = {"Dyn": lambda i, qi, si: old[i]["q"][qi][("res", "res2")[si]]["F@0.05"],
             "SR": lambda i, qi, si: old[i]["q"][qi][("res", "res2")[si]]["SR@0.05"],
             "joint:full": lambda i, qi, si: ss[i]["seed"][SEEDS[si]][qi]["joint:full@0.05"]}
    check = {}
    for name, get in saved.items():
        pairs = [(new[i]["seed"][s][qi]["res"][name], get(i, qi, si)) for i in range(min(n, 8))
                 for qi in range(4) for si, s in enumerate(SEEDS)]
        check[name] = dict(n=len(pairs), pred_differ=sum(x["pred"] != y["pred"] for x, y in pairs),
                           max_abs_kl_diff=max(abs(x["kl"] - y["kl"]) for x, y in pairs))
    print("reproduction", check)

    rows = {}  # (method, seed) -> list[n] of list[4]
    for i in range(n):
        for qi in range(4):
            teacher = main_run[i]["q"][qi]["teacher"]["pred"]
            na, lq = main_run[i]["na"], len(data[i]["questions"][qi]["ids"])
            for si, seed in enumerate(SEEDS):
                res = new[i]["seed"][seed][qi]["res"]
                for m in METHODS:
                    if m in ("U4", "U2"):
                        r = main_run[i]["q"][qi]["res"][m] if si == 0 else old[i]["q"][qi]["res2"][m]
                    elif m in saved:
                        r = saved[m](i, qi, si)
                    else:
                        r = res[m]
                    d = dict(em=r["em"], f1=r["f1"], kl=r["kl"], gold=r["gold"], agree=W.em_f1(r["pred"], teacher)[0],
                             pred=r["pred"])
                    st = res.get(m, {}).get("stats")
                    ref = {"U4": "U4@0", "U2": "U2@0"}.get(m)
                    ntok = None
                    if ref:
                        d.update(cover=float(m == "U4"), bits=4.0 if m == "U4" else 2.0, kshare=0.5)
                        d["bytes"] = bytes_old[m, i, qi, seed]
                    else:
                        cells, pos0 = st["cells"], st["pos0"]
                        d.update(cover=st["cover"], kshare=st["k"], ov_static=st["ov_static"], ov_dyn=st["ov_dyn"],
                                 cells=cells, bits=2 + 2 * cells / (na * 512))
                        # same cells -> same codes and scales; only the selection metadata differs
                        base = bytes_old["SR@0.05", i, qi, seed]  # that estimate carries no metadata
                        nc, chunk_meta = math.ceil(na / 32), math.ceil(na / 32) / 8
                        meta = {"SR": 0, "joint:full": 0, "A": 0, "B": 0, "Dyn": chunk_meta, "C": chunk_meta,
                                "D": 2 * chunk_meta, "E": 512 * nc / 8, "F": chunk_meta}[m]
                        d["meta_bytes"] = meta
                        d["bytes_no_meta"] = base
                        d["bytes"] = base + meta
                    rows.setdefault((m, seed), [[None] * 4 for _ in range(n)])[i][qi] = d

    for key in [(m, s) for m in METHODS for s in SEEDS]:
        assert all(q is not None for art in rows[key] for q in art), key
    keys = (*METRICS, "bytes", "cover", "bits", "kshare")
    arr = {(m, s): {k: np.array([np.mean([q[k] for q in art]) for art in rows[m, s]])
                    * (1 if k in ("kl", "bytes", "bits", "kshare") else 100) for k in keys} for m, s in rows}
    for m in METHODS:  # the two seeds share the articles: average within the article first
        arr[m, "mean"] = {k: (arr[m, 4242][k] + arr[m, 777][k]) / 2 for k in keys}
    idx = np.random.default_rng(0).integers(0, n, (10000, n))

    def ci(a):
        lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
        return [float(a.mean()), float(lo), float(hi)]

    views = (*SEEDS, "mean")
    table = {m: {str(v): {k: ci(arr[m, v][k]) for k in METRICS}
                 | {k: float(arr[m, v][k].mean()) for k in ("bytes", "cover", "bits", "kshare")} for v in views}
             for m in METHODS}

    def diff(p, q):
        out = {}
        for v in views:
            e = {k: ci(arr[p, v][k] - arr[q, v][k]) for k in METRICS}
            a, b = arr[p, v]["kl"], arr[q, v]["kl"]
            r = 1 - a[idx].mean(1) / b[idx].mean(1)
            e["kl_reduction"] = [float(1 - a.mean() / b.mean()), *map(float, np.percentile(r, [2.5, 97.5]))]
            out[str(v)] = e
        return out

    diffs = {f"{p} - {q}": diff(p, q) for p in METHODS for q in METHODS if p != q
             and METHODS.index(p) > METHODS.index(q)}
    for p in ("Dyn", "C", "D", "E", "F"):
        diffs[f"{p} - U4"] = diff(p, "U4")

    def verdict_a(p, q):
        d = diffs.get(f"{p} - {q}") or diff(p, q)
        m, s = d["mean"], [d[str(x)] for x in SEEDS]
        c1 = m["em"][0] >= 3 and m["em"][1] > 0 and all(x["em"][0] > 0 for x in s)
        c2 = (m["f1"][0] >= 2 and m["f1"][1] > 0 and m["kl_reduction"][0] >= 0.2 and m["em"][0] >= 0
              and all(x["f1"][0] > 0 and x["kl_reduction"][0] > 0 for x in s))
        v = "GO" if c1 or c2 else "STOP" if m["em"][2] < 2 else "INCONCLUSIVE"
        return dict(verdict=v, condition1=c1, condition2=c2)

    def verdict_b(p):
        d = diffs[f"{p} - Dyn"]
        m, s = d["mean"], [d[str(x)] for x in SEEDS]
        conds = dict(em=m["em"][0] >= 1 and m["f1"][0] >= 0 and all(x["em"][0] > 0 for x in s),
                     f1=m["f1"][0] >= 1 and m["em"][0] >= 0 and all(x["f1"][0] > 0 for x in s),
                     kl=(m["kl_reduction"][0] >= 0.2 and m["em"][0] >= 0 and m["f1"][0] >= 0
                         and all(x["kl_reduction"][0] > 0 for x in s)))
        met = [k for k, v in conds.items() if v]
        confirmed = [k for k in met if m["kl_reduction" if k == "kl" else k][1] > 0]
        return dict(met=met, confirmed_by_ci=confirmed,
                    status="met" if confirmed else "promising, not confirmed" if met else "not met")

    ps, pd, pn = sel["primary_static"], sel["primary_dynamic"], sel["primary_new_dynamic"]
    verdicts = dict(A_primary=dict(pair=f"{pd} vs {ps}", **verdict_a(pd, ps)),
                    A_sensitivity={f"{p} vs {q}": verdict_a(p, q) for p in DYN for q in STATIC},
                    B_primary=dict(method=pn, **verdict_b(pn)), B_all={p: verdict_b(p) for p in ("C", "D", "E", "F")})

    # ---- calibration table, allocation, timing, cost
    cal = [load(os.path.join(OUT, "calib"), i) for i in range(64)]
    calib = {m: {str(s): {k: float(np.mean([q["res"][m][k] for r in cal for q in r["seed"][s]])) *
                          (1 if k == "kl" else 100) for k in ("kl", "em", "f1", "gold")} for s in SEEDS}
             for m in cal[0]["seed"][SEEDS[0]][0]["res"]}
    alloc = {}
    for m in ["joint:full", "Dyn", "SR", *[x for x in NEW]]:
        for s in SEEDS:
            h = np.mean([q["res"][m]["stats"]["head"].float().numpy() for r in new for q in r["seed"][s]], axis=0)
            st = [q["res"][m]["stats"] for r in new for q in r["seed"][s]]
            alloc[f"{m} seed{s}"] = dict(
                k_share=float(h[:, 0].sum()), per_layer_share=[float(x) for x in h.sum((1, 2))],
                per_head_share_layer_kv_head=np.round(h, 6).tolist(),
                answer_coverage_pct=100 * float(np.mean([x["cover"] for x in st])),
                overlap_with_jointfull=float(np.mean([x["ov_static"] for x in st])),
                overlap_with_dynamic=float(np.mean([x["ov_dyn"] for x in st])))
    qs = [q for r in new for s in SEEDS for q in r["seed"][s]]
    timing = dict(attention_ms=1000 * float(np.median([q["att"] for q in qs])),
                  head_attention_ms=1000 * float(np.median([q["head_att"] for q in qs])),
                  cpu_select_ms={k: 1000 * float(np.median([q["select_seconds"][k] for q in qs]))
                                 for k in qs[0]["select_seconds"]})
    clock = json.load(open(os.path.join(OUT, "clock.json")))
    probe = json.load(open(os.path.join(OUT, "probe.json")))
    all_of = lambda s: [load(os.path.join(OUT, s), int(f[:-3])) for f in os.listdir(os.path.join(OUT, s)) if f.endswith(".pt")]
    cost = {f"{s}_article_gpu_minutes": sum(r["seconds"] for r in all_of(s)) / 60 for s in ("sens", "calib", "test")}
    cost.update(probe_gpu_minutes=probe["seconds"] / 60, wall_minutes=(clock["end"] - clock["start"]) / 60,
                workers=clock["workers_started"], upper_bound_gpu_minutes=4 * (clock["end"] - clock["start"]) / 60
                + probe["seconds"] / 60,
                peak_gpu_gib=max(r["peak_gib"] for r in all_of("test")),
                full_article_kv_mib=float(np.mean([r["na"] for r in main_run]) * 2048 * 32 * 2 / 2 ** 20))

    out = dict(n_test_articles=n, selection=sel, reproduction=check, verdicts=verdicts, table=table, diffs=diffs,
               calib=calib, timing=timing, cost=cost)
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    json.dump(alloc, open(os.path.join(RES, "alloc.json"), "w"))

    with open(os.path.join(RES, "per_sample_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "question", "seed", "method", "em", "f1", "kl", "gold_top1", "agree_exact", "mean_code_bits",
                    "kv_bytes_est", "metadata_bytes", "answer_cover", "k_share", "prediction"])
        for (m, s), rr in sorted(rows.items()):
            for a, art in enumerate(rr):
                for qi, d in enumerate(art):
                    w.writerow([a, qi, s, m, d["em"], round(d["f1"], 4), round(d["kl"], 5), round(d["gold"], 4), d["agree"],
                                round(d["bits"], 4), round(d["bytes"]), round(d.get("meta_bytes", 0)),
                                round(d["cover"], 4), round(d["kshare"], 4), d["pred"]])
    with open(os.path.join(RES, "per_sample_calib.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "question", "seed", "method", "em", "f1", "kl", "gold_top1", "prediction"])
        for a, r in enumerate(cal):
            for s in SEEDS:
                for qi, q in enumerate(r["seed"][s]):
                    for m, d in q["res"].items():
                        w.writerow([a, qi, s, m, d["em"], round(d["f1"], 4), round(d["kl"], 5), round(d["gold"], 4), d["pred"]])
    for name in ("tables.pt", "selection.json", "clock.json", "probe.json"):
        shutil.copy(os.path.join(OUT, name), RES)
    shutil.copy(os.path.join(OUT, "launch.log"), os.path.join(RES, "launch_log.txt"))

    print("\nselection", {k: v for k, v in sel.items() if k not in ("calib", "calib_kl")})
    print("\ncalib (mean of seeds): kl em f1")
    for m, v in calib.items():
        print(f"  {m:11s}", " ".join(f"{(v['4242'][k] + v['777'][k]) / 2:.4f}" for k in ("kl", "em", "f1")))
    for v in views:
        print(f"\n== {v}   em f1 kl gold agree | MiB bits cover k")
        for m in METHODS:
            t = table[m][str(v)]
            print(f"  {m:11s}", " ".join(f"{t[k][0]:.3f}" for k in METRICS),
                  f"| {t['bytes'] / 2 ** 20:.2f} {t['bits']:.3f} {t['cover']:.1f} {t['kshare']:.3f}")
    show = [f"Dyn - {s}" for s in ("joint:full", "A", "B")] + [f"{p} - Dyn" for p in ("C", "D", "E", "F")]
    show += [f"{p} - {s}" for p in ("C", "D", "E", "F") for s in STATIC] + [f"{p} - U4" for p in DYN]
    show += ["A - joint:full", "B - joint:full", "D - C", "F - E"]
    for name in show:
        d = diffs.get(name) or diff(*name.split(" - "))
        print("\n" + name)
        for v, e in d.items():
            print(f"  {v:5s}", "  ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in e.items() if k not in ("gold",)))
    print("\nverdicts", json.dumps(verdicts, indent=1))
    for k, v in alloc.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else None) for a, b in v.items() if not a.startswith("per_")},
              "layers/8", [round(sum(v["per_layer_share"][j:j + 8]), 3) for j in range(0, 32, 8)])
    print(json.dumps(timing), json.dumps(cost))


if __name__ == "__main__":
    main()
