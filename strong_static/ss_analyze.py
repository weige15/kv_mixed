"""CPU only (PLAN.md sections 4 and 6).  Reads work/{sens,screen,gen,test} and the saved explore_budget / main test runs;
writes results/summary.json, per_sample_test.csv, per_sample_calib.csv, allocation.json and copies the tables/selections."""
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
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import sslib as S  # noqa: E402
import worker as W  # noqa: E402
from data import MODEL_PATH  # noqa: E402
from export import kv_bytes  # noqa: E402

SEEDS = (4242, 777)
METRICS = ("em", "f1", "kl", "gold", "agree")
load = lambda d, n: [torch.load(os.path.join(d, f"{i}.pt"), weights_only=False) for i in range(n)]


def main():
    os.makedirs(RES, exist_ok=True)
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    short = json.load(open(os.path.join(OUT, "shortlist.json")))
    new = load(os.path.join(OUT, "test"), 512)
    old = load(os.path.join(ROOT, "explore_budget", "work", "xtest"), 512)
    main_run = load(os.path.join(ROOT, "work", "test"), 512)
    data = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"]) + 1
    S1, S2, SP = sel["S1"], sel["S2"], sel["SPos"]

    # ---- reproduction check: the new code must give the saved Sink+Recent numbers
    check = {}
    for si, (seed, key) in enumerate(zip(SEEDS, ("res", "res2"))):
        a = [(q["pred"], q["kl"]) for r in new for q in (x["SR@0.05"] for x in r["seed"][seed])]
        b = [(q["pred"], q["kl"]) for r in old for q in (x[key]["SR@0.05"] for x in r["q"])]
        check[str(seed)] = dict(n=len(a), pred_differ=sum(x[0] != y[0] for x, y in zip(a, b)),
                                max_abs_kl_diff=max(abs(x[1] - y[1]) for x, y in zip(a, b)))
    print("reproduction", check)

    # ---- per-question rows: name -> budget
    reuse = {"Dynamic@0.05": "F@0.05", "Dynamic@0.025": "F@0.025", "SR@0.05": "SR@0.05", "LayerWise@0.05": "I@0.05"}
    static_new = {f"{S1}@0.05": "S1@0.05", f"{S2}@0.05": "S2@0.05", f"{SP}@0.05": "SPos@0.05", f"{S1}@0.1": "S1@0.1",
                  f"{S1}@0.25": "S1@0.25"}
    rows = {}  # (method, seed) -> list[512] of list[4] of dict

    def add(method, seed, a, qi, r, budget, kind):
        q = data[a]["questions"][qi]
        teacher = main_run[a]["q"][qi]["teacher"]["pred"]
        na, lmax = main_run[a]["na"], max(len(x["ids"]) for x in data[a]["questions"])
        B = {"u4": na, "u2": 0}.get(kind, round(budget * (na + lmax)) - lmax)
        d = dict(em=r["em"], f1=r["f1"], kl=r["kl"], gold=r["gold"], agree=W.em_f1(r["pred"], teacher)[0], pred=r["pred"])
        # static position-independent tables need no per-request selection metadata; Dynamic keeps a chunk mask
        meta = math.ceil(na / 32) / 8
        d["bytes"] = kv_bytes(na, B, len(q["ids"]), ntok(r["pred"]), kind) - (meta if kind == "static" else 0)
        rows.setdefault((method, seed), [[None] * 4 for _ in range(512)])[a][qi] = d

    for a in range(512):
        for qi in range(4):
            for si, seed in enumerate(SEEDS):
                key = ("res", "res2")[si]
                for name, src in reuse.items():
                    add(name, seed, a, qi, old[a]["q"][qi][key][src], float(src.split("@")[1]),
                        "mixed" if name.startswith("Dyn") else "static")
                for n, kind in (("U4", "u4"), ("U2", "u2")):
                    r = main_run[a]["q"][qi]["res"][n] if si == 0 else old[a]["q"][qi]["res2"][n]
                    add(n, seed, a, qi, r, 0, kind)
                for src, name in static_new.items():
                    add(name, seed, a, qi, new[a]["seed"][seed][qi][src], float(src.split("@")[1]), "static")
    methods = sorted({m for m, _ in rows})
    arr = {(m, s): {k: np.array([np.mean([q[k] for q in art]) for art in rows[m, s]]) * (1 if k in ("kl", "bytes") else 100)
                    for k in (*METRICS, "bytes")} for m, s in rows}

    # ---- calibration-selected rotation: lower calibration KL (screen stage)
    calib_name = {"Dynamic": "F", "SR": "SR", "LayerWise": "LW", "U4": "U4", "U2": "U2", "S1": S1, "S2": S2, "SPos": SP}
    chosen = {}
    for m in methods:
        t = short["screen"][calib_name[m.split("@")[0]]]
        chosen[m] = min(SEEDS, key=lambda s: t[f"kl_{s}"])
    for m in methods:
        arr[m, "selected"] = arr[m, chosen[m]]
        arr[m, "mean"] = {k: (arr[m, SEEDS[0]][k] + arr[m, SEEDS[1]][k]) / 2 for k in arr[m, SEEDS[0]]}

    idx = np.random.default_rng(0).integers(0, 512, (10000, 512))

    def ci(a):
        lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
        return [float(a.mean()), float(lo), float(hi)]

    views = (*SEEDS, "mean", "selected")
    table = {m: {str(v): {k: ci(arr[m, v][k]) for k in METRICS} | dict(mib=float(arr[m, v]["bytes"].mean() / 2 ** 20))
                 for v in views} for m in methods}
    pairs = [("Dynamic@0.05", "SR@0.05"), ("Dynamic@0.05", "S1@0.05"), ("S1@0.05", "SR@0.05"), ("Dynamic@0.05", "U4"),
             ("Dynamic@0.05", "S2@0.05"), ("Dynamic@0.05", "SPos@0.05"), ("Dynamic@0.05", "LayerWise@0.05"),
             ("Dynamic@0.05", "S1@0.1"), ("Dynamic@0.05", "S1@0.25"), ("Dynamic@0.025", "S1@0.05")]
    diffs = {}
    for p, q in pairs:
        d = {}
        for v in views:
            e = {k: ci(arr[p, v][k] - arr[q, v][k]) for k in METRICS}
            a, b = arr[p, v]["kl"], arr[q, v]["kl"]
            r = 1 - a[idx].mean(1) / b[idx].mean(1)
            e["kl_reduction"] = [float(1 - a.mean() / b.mean()), *map(float, np.percentile(r, [2.5, 97.5]))]
            d[str(v)] = e
        diffs[f"{p} - {q}"] = d

    # ---- bytes at equal quality: how much memory the best static needs to reach Dynamic at 5 %
    ladder = ["S1@0.05", "S1@0.1", "S1@0.25", "U4"]
    capacity = {}
    for v in views:
        for k in ("em", "f1", "kl"):
            sign = -1 if k == "kl" else 1
            y = np.stack([sign * arr[m, v][k] for m in ladder], 1)
            x = np.array([arr[m, v]["bytes"].mean() / 2 ** 20 for m in ladder])
            t = sign * arr["Dynamic@0.05", v][k]
            boot_y, boot_t = y[idx].mean(1), t[idx].mean(1)
            need = lambda yy, tt: next((float(np.interp(tt, [yy[i - 1], yy[i]], [x[i - 1], x[i]])) if i else float(x[0])
                                        for i in range(len(x)) if yy[i] >= tt), math.inf)
            point = need(y.mean(0), t.mean())
            res = np.array([need(yy, tt) for yy, tt in zip(boot_y, boot_t)])
            dyn = float(arr["Dynamic@0.05", v]["bytes"].mean() / 2 ** 20)
            sav = 1 - dyn / res  # inf (static never gets there, even with all 4 bit) -> saving 1
            capacity[f"{v} {k}"] = dict(dynamic_mib=dyn, static_mib_needed=point,
                                        saving_pct=100 * (1 - dyn / point),
                                        saving_pct_ci=[float(100 * np.percentile(sav, q, method="nearest")) for q in (2.5, 97.5)],
                                        frac_static_never_reaches=float(np.isinf(res).mean()),
                                        ladder_mib=x.tolist(), ladder_value=(sign * y.mean(0)).tolist(),
                                        target=float(sign * t.mean()))

    # ---- calibration tables (both seeds) and cost
    screen = load(os.path.join(OUT, "screen"), 64)
    gen = load(os.path.join(OUT, "gen"), 64)
    calib = {}
    for stage, rr in (("screen", screen), ("gen", gen)):
        calib[stage] = {n: {str(s): {k: float(np.mean([q[n][k] for r in rr for q in r["seed"][s]])) *
                                     (1 if k == "kl" else 100) for k in rr[0]["seed"][s][0][n] if k != "pred"}
                            for s in SEEDS} for n in rr[0]["seed"][SEEDS[0]][0]}
    sens = load(os.path.join(OUT, "sens"), 64)
    clock = json.load(open(os.path.join(OUT, "clock.json")))
    cost = {f"{n}_gpu_seconds": sum(r["seconds"] for r in load(os.path.join(OUT, n), k))
            for n, k in (("sens", 64), ("screen", 64), ("gen", 64), ("test", 512))}
    cost["wall_minutes"] = (clock["end"] - clock["start"]) / 60
    na = np.mean([r["na"] for r in main_run])
    cost["full_article_kv_mib_estimate"] = float(na * 2048 * 32 * 2 / 2 ** 20)
    cost["dynamic_mask_bytes_per_request"] = float(math.ceil(na / 32) / 8)
    cost["static_table_bytes"] = S.NSLOT * S.NB * 4

    # ---- what the selected static configurations look like, and how often they cover the answer
    tables = torch.load(os.path.join(OUT, "tables.pt"), weights_only=False)["all"]
    alloc = {}
    for si, seed in enumerate(SEEDS):
        for name in dict.fromkeys((S1, S2, SP)):
            na_, B = 3757, 165
            m = S.mask(name, na_, B, tables[si]).float()
            total = m.sum()
            cover = []
            for a in range(512):
                n = main_run[a]["na"]
                lmax = max(len(x["ids"]) for x in data[a]["questions"])
                mm = S.mask(name, n, round(0.05 * (n + lmax)) - lmax, tables[si]).float().mean((0, 1, 2))
                cover += [float(mm[q["ans_tok"]].mean()) for q in data[a]["questions"]]
            b = S.bucket_positions(na_)
            alloc[f"{name} seed{seed}"] = dict(
                k_share=float(m[:, 0].sum() / total),
                layers_0_7=float(m[:8].sum() / total), layers_8_15=float(m[8:16].sum() / total),
                layers_16_23=float(m[16:24].sum() / total), layers_24_31=float(m[24:].sum() / total),
                first_128=float(m[..., 1:128].sum() / total), middle=float(m[..., 128:na_ - 512].sum() / total),
                last_512=float(m[..., na_ - 512:].sum() / total),
                slots_with_any=int((m.sum(-1) > 0).sum()),
                answer_token_4bit_coverage_pct=100 * float(np.mean(cover)))

    json.dump(dict(selection=sel, chosen_seed=chosen, reproduction=check, table=table, diffs=diffs, capacity=capacity,
                   calib=calib, cost=cost), open(os.path.join(RES, "summary.json"), "w"), indent=1)
    json.dump(alloc, open(os.path.join(RES, "allocation.json"), "w"), indent=1)

    with open(os.path.join(RES, "per_sample_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "question", "seed", "method", "em", "f1", "kl", "gold_top1", "agree_exact", "kv_bytes_est", "prediction"])
        for (m, s), rr in sorted(rows.items()):
            for a, art in enumerate(rr):
                for qi, d in enumerate(art):
                    w.writerow([a, qi, s, m, d["em"], round(d["f1"], 4), round(d["kl"], 5), round(d["gold"], 4), d["agree"],
                                round(d["bytes"]), d["pred"]])
    with open(os.path.join(RES, "per_sample_calib.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "article", "question", "seed", "method", "em", "f1", "kl", "gold_top1", "prediction"])
        for stage, rr in (("screen", screen), ("gen", gen)):
            for a, r in enumerate(rr):
                for s in SEEDS:
                    for qi, q in enumerate(r["seed"][s]):
                        for n, d in q.items():
                            w.writerow([stage, a, qi, s, n, d.get("em", ""), round(d["f1"], 4) if "f1" in d else "",
                                        round(d["kl"], 5), round(d["gold"], 4), d.get("pred", "")])
    for n in ("tables.pt", "selection.json", "shortlist.json", "clock.json"):
        shutil.copy(os.path.join(OUT, n), RES)
    shutil.copy(os.path.join(OUT, "launch.log"), os.path.join(RES, "launch_log.txt"))

    # ---- console report
    short_name = lambda m: m.replace("S1", S1).replace("S2", S2).replace("SPos", SP)
    print("chosen seeds", chosen)
    for v in views:
        print(f"\n== {v}")
        for m in methods:
            t = table[m][str(v)]
            print(f"  {short_name(m):22s} em {t['em'][0]:5.2f} f1 {t['f1'][0]:5.2f} kl {t['kl'][0]:.4f} gold {t['gold'][0]:5.2f} agree {t['agree'][0]:5.2f} MiB {t['mib']:.2f}")
    for n, d in diffs.items():
        print("\n" + n)
        for v, e in d.items():
            print(f"  {v:9s}", "  ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in e.items()))
    print()
    for k, v in capacity.items():
        print(k, {a: (np.round(b, 2).tolist() if isinstance(b, (float, list)) else b) for a, b in v.items()})
    print(json.dumps(alloc, indent=1))
    print(cost)
    for n, v in calib["gen"].items():
        print(n, v)


if __name__ == "__main__":
    main()
