"""CPU only, after `evaluate.py`.  Secondary analyses (not gating): re-prefill timing, budget sweep, swap split, memory
accounting, raw data.  Writes results/*.csv and results/extra.json.  Usage: export.py"""
import csv
import glob
import json
import math
import os

import numpy as np
import torch
from transformers import AutoTokenizer

import evaluate as V
from data import MODEL_PATH

OUT = os.path.join(V.ROOT, "results")
FRACS = (0.05, 0.10, 0.15, 0.25, 0.40)


def load(stage, n):
    fs = [os.path.join(V.WORK, stage, f"{i}.pt") for i in range(n)]
    return [torch.load(f, weights_only=False) for f in fs]


def per_article(rows, fn):
    return np.array([np.mean([fn(q) for q in r["q"]]) for r in rows])


L, VALS, SCALES = 32, 2048, 16  # values per token and layer (K+V, 8 heads x 128); 16-bit scales per token and layer


def kv_bytes(na, B, lq, gen, kind):
    """estimated KV bytes of one request: codes, per-token scales, exact BOS, selection metadata.  kind: u4, u2, mixed, layer"""
    T = na + lq + gen
    art = {"u4": na * 4, "u2": na * 2}.get(kind, B * 4 + (na - B) * 2)
    codes = (art + (lq + gen) * 4) * VALS * L / 8
    scales = T * L * SCALES * 2
    bos = VALS * L * 2 - VALS * L * 2 / 8  # position 0 stays bf16 (one of the article tokens counted above)
    mask = {"u4": 0, "u2": 0, "layer": L * 2}.get(kind, math.ceil(na / 32) / 8)
    return codes + scales + bos + mask


def budget(na, lmax, frac):
    return round(frac * (na + lmax)) - lmax


KIND = dict(U4="u4", U2="u2", I="layer")


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open(os.path.join(V.WORK, "config.json")))
    nrep = 0
    while os.path.exists(os.path.join(V.WORK, "reprefill", f"{nrep}.pt")):  # stopped early on request: the finished prefix
        nrep += 1
    test, rep, sweep = load("test", 512), load("reprefill", nrep), load("sweep", 128)
    data = torch.load(os.path.join(V.WORK, "test.pt"), weights_only=False)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    x = {}

    with open(os.path.join(OUT, "raw_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timing", "article", "question", "question_text", "gold", "arm", "prediction", "em", "f1", "gold_top1", "kl",
                    "first_token_max_dlogp"])
        for timing, rows in (("compress", test), ("reprefill", rep)):
            for a, r in enumerate(rows):
                for i, q in enumerate(r["q"]):
                    d = data[a]["questions"][i]
                    w.writerow([timing, a, i, d["q"], d["answer"], "exact", q["teacher"]["pred"] if "teacher" in q else "",
                                q.get("teacher", {}).get("em", ""), q.get("teacher", {}).get("f1", ""), "", "", ""])
                    for n, m in q["res"].items():
                        w.writerow([timing, a, i, d["q"], d["answer"], n, m["pred"], m["em"], round(m["f1"], 4),
                                    round(m["gold"], 4), round(m["kl"], 5), round(m["d1"], 4)])
    ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"]) + 1
    with open(os.path.join(OUT, "raw_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "question", "arm", "budget", "allocation", "prediction", "em", "f1", "gold_top1", "kl",
                    "article_tokens", "article_tokens_4bit", "question_tokens", "generated_tokens", "kv_bytes_est"])

        def row(a, i, n, f_, m, na, lmax, lq):
            kind = KIND.get(n, "mixed")
            B = dict(u4=na, u2=0).get(kind, budget(na, lmax, float(f_) if f_ else 0.15))
            g = ntok(m["pred"])
            alloc = dict(F="dynamic", H="gold-evidence heuristic", U4="uniform", U2="uniform").get(n, "static")
            w.writerow([a, i, n, f_, alloc, m["pred"], m["em"], round(m["f1"], 4), round(m["gold"], 4), round(m["kl"], 5),
                        na, B, lq, g, round(kv_bytes(na, B, lq, g, kind))])

        for a in range(128):
            na, lmax = test[a]["na"], max(q["lq"] for q in test[a]["q"])
            for i, q in enumerate(sweep[a]["q"]):
                lq = test[a]["q"][i]["lq"]
                for n, m in q["res"].items():
                    name, f_ = n.split("@")
                    row(a, i, name, f_, m, na, lmax, lq)
                for n in ("SR", "D", "E0", "F", "H", "I"):  # 15 % from the main run
                    row(a, i, n, "0.15", test[a]["q"][i]["res"][n], na, lmax, lq)
                for n in ("U4", "U2"):
                    row(a, i, n, "", test[a]["q"][i]["res"][n], na, lmax, lq)

    x["n_reprefill"] = nrep
    x["sweep_bytes"] = {}
    for f_ in FRACS:
        sh, by = [], []
        for a in range(128):
            na, lmax = test[a]["na"], max(q["lq"] for q in test[a]["q"])
            B = budget(na, lmax, f_)
            for q in test[a]["q"]:
                sh.append((B + q["lq"]) / (na + q["lq"]))
                by.append(kv_bytes(na, B, q["lq"], ntok(q["res"]["F"]["pred"]), "mixed"))
        x["sweep_bytes"][str(f_)] = dict(share4=float(np.mean(sh)), kv_mib=float(np.mean(by) / 2 ** 20))
    x["sweep_bytes"].update({n: dict(kv_mib=float(np.mean([kv_bytes(r["na"], 0, q["lq"], ntok(q["res"][n]["pred"]), KIND[n])
                                                          for r in test[:128] for q in r["q"]]) / 2 ** 20)) for n in ("U4", "U2")})
    # dynamic vs static at the same budget, paired by article (first 128 articles)
    x["sweep_diffs"] = {}
    for f_ in FRACS:
        val = lambda n: per_article(test[:128] if f_ == 0.15 else sweep, lambda q: q["res"][n if f_ == 0.15 else f"{n}@{f_}"]["em"])
        x["sweep_diffs"][str(f_)] = {f"{a}-{b}": V.boot(100 * (val(a) - val(b))) for a, b in (("F", "SR"), ("F", "D"), ("F", "I"), ("H", "F"))}

    # first answer token: share of questions whose first-token log-probs moved
    x["first_token_affected"] = {t: {n: float(np.mean([q["res"][n]["d1"] > 1e-3 for r in rows for q in r["q"]])) for n in ("U4", "U2")}
                                 for t, rows in (("compress", test), ("reprefill", rep))}

    # previous run's timing: same gate rule, descriptive (G = one other-paragraph donor, E = one seed)
    S = cfg["S"]
    R = {}
    arms = ["U4", "U2", "SR", "D", "E0", "F", "G_diff0", "H", "I"]
    for a in arms:
        R[a] = {m: V.boot(per_article(rep, lambda q: q["res"][a][m]) * (1 if m == "kl" else 100)) for m in V.METRICS}
    d = lambda a, b: 100 * (per_article(rep, lambda q: q["res"][a]["em"]) - per_article(rep, lambda q: q["res"][b]["em"]))
    pairs = dict(A=("H", "D"), B=("F", S), C=("F", "G_diff0"), D=("H", "F"))
    x["reprefill"] = dict(arms=R, gates={g: dict(pair=f"{a}-{b}", **V.verdict(d(a, b), V.THRESH[g])) for g, (a, b) in pairs.items()})

    # budget sweep, first 128 articles (0.15 and the uniform arms come from the main run on the same articles)
    sub = test[:128]
    x["sweep"] = {}
    for n in ("SR", "D", "E0", "F", "H", "I"):
        x["sweep"][n] = {}
        for f in FRACS:
            rows, key = (sub, n) if f == 0.15 else (sweep, f"{n}@{f}")
            x["sweep"][n][str(f)] = {m: V.boot(per_article(rows, lambda q: q["res"][key][m]) * (1 if m == "kl" else 100))
                                     for m in ("em", "f1", "kl")}
    x["sweep_ref"] = {n: {m: V.boot(per_article(sub, lambda q: q["res"][n][m]) * (1 if m == "kl" else 100)) for m in ("em", "f1", "kl")}
                      for n in ("U4", "U2")}

    # swap: ordered (question, donor) pairs by whether both questions' evidence is in the same paragraph; all reported
    x["swap"] = {}
    for timing, rows in (("compress", test),):
        for kind, keys in (("same", ["G_same0"]), ("diff", ["G_diff0", "G_diff1"])):
            own = {m: per_article(rows, lambda q: q["res"]["F"][m]) for m in ("em", "f1", "gold", "kl")}
            sw = {m: per_article(rows, lambda q: np.mean([q["res"][k][m] for k in keys])) for m in own}
            flips = [(q["res"]["F"]["em"], q["res"][k]["em"]) for r in rows for q in r["q"] for k in keys]
            x["swap"][kind] = dict(
                own={m: V.boot(v * (1 if m == "kl" else 100)) for m, v in own.items()},
                swapped={m: V.boot(v * (1 if m == "kl" else 100)) for m, v in sw.items()},
                diff={m: V.boot((own[m] - sw[m]) * (1 if m == "kl" else 100)) for m in own},
                own_only_right=float(np.mean([a > b for a, b in flips])), swapped_only_right=float(np.mean([b > a for a, b in flips])),
                recall_own=V.boot([100 * np.mean([q["mask"]["F"]["ans"] for q in r["q"]]) for r in rows]),
                recall_swapped=V.boot([100 * np.mean([q["mask"][k]["ans"] for q in r["q"] for k in keys]) for r in rows]))

    # memory accounting, mean over test questions (bytes per request)
    acc = []
    for a, r in enumerate(test):
        na, B = r["na"], r["B"]
        for q in r["q"]:
            lq = q["lq"]
            gen = len(tok(q["res"]["F"]["pred"], add_special_tokens=False)["input_ids"]) + 1
            T = na + lq + gen
            codes = (B * 4 + (na - B) * 2 + (lq + gen) * 4) * VALS * L / 8
            scales = T * L * SCALES * 2
            bos = VALS * L * 2 - VALS * L * 2 / 8  # position 0 stays bf16 (it is one of the article tokens counted above)
            mask = na / 8 if cfg["F"].endswith("token") else math.ceil(na / 32) / 8
            acc.append(dict(tokens=T, codes=codes, scales=scales, bos_exact=bos, mask=mask, total=codes + scales + bos + mask,
                            total_u4=T * VALS * L * 4 / 8 + scales + bos, total_u2=(na * 2 + (lq + gen) * 4) * VALS * L / 8 + scales + bos,
                            exact_bf16=T * VALS * L * 2, temp_full_article=na * VALS * L * 2,
                            temp_attention=lq * (na + lq) * 32 * 4, bits_codes=codes * 8 / (T * VALS * L),
                            bits_all=(codes + scales + bos + mask) * 8 / (T * VALS * L), share4=(B + lq) / (na + lq)))
    x["memory"] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}
    x["memory"]["share4_max"] = float(max(m["share4"] for m in acc))

    # heatmap data: the first three test articles (not chosen by result)
    x["heatmap"] = []
    for a in range(3):
        r = test[a]
        x["heatmap"].append(dict(article=a, na=r["na"], rows=[dict(chunk=q["F_chunk"], span=q["span"], ans=q["ans_tok"],
                                                                   question=data[a]["questions"][i]["q"],
                                                                   em=q["res"]["F"]["em"]) for i, q in enumerate(r["q"])]))
    json.dump(x, open(os.path.join(OUT, "extra.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in x.items() if k not in ("heatmap", "sweep")}, indent=1))


if __name__ == "__main__":
    main()
