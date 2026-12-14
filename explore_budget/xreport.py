"""Writes RESULT_EXPLORE.md from results/*.json and the hand-written text below.  CPU."""
import csv, json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda n: json.load(open(os.path.join(HERE, "results", n)))
S, K, C, Z = J("summary.json"), J("checks.json"), J("capacity_seeds.json"), J("seed_check.json")
FR = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0]
D = defaultdict(list)
for r in csv.DictReader(open(os.path.join(HERE, "results", "per_sample.csv"))):
    D[r["method"], r["rep"], float(r["budget"])].append((float(r["em"]), float(r["f1"]), float(r["kl"])))
av = lambda m, rep, f: np.array(D[m, rep, f]).mean(0)
pct = lambda f: f"{100 * f:g}%"
d3 = lambda c: f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def method_table(rep, methods):
    head = "| 預算 | KV MiB（估算） | " + " | ".join(n for _, n in methods) + " |\n|" + "---|" * (len(methods) + 2)
    rows = [head]
    for f in FR:
        cells = []
        for m, _ in methods:
            e = av(m, rep, f)
            cells.append(f"{100 * e[0]:.1f} / {100 * e[1]:.1f} / {e[2]:.3f}")
        rows.append(f"| {pct(f)} | {S['per_budget'][str(f)]['F']['mib']:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def diff_table():
    rows = ["| 預算 | F − Sink+Recent | F − Static Position | F − Layer-wise | F − 校準最強靜態 | F1：F − Sink+Recent | seed 2：F − Sink+Recent | 兩 seed 平均 |", "|" + "---|" * 8]
    for f in FR[1:-1]:
        e = S["per_budget"][str(f)]
        rows.append(f"| {pct(f)} | {d3(e['F-SR']['em'])} | {d3(e['F-D']['em'])} | {d3(e['F-I']['em'])} | {d3(e['F-Sbest']['em'])} | "
                    f"{d3(e['F-SR']['f1'])} | {d3(K['rep2:all512'][str(f)]['F-SR'])} | {d3(K['F_minus_SR_both_reps'][str(f)])} |")
    return "\n".join(rows)


def sel_table():
    sel = json.load(open(os.path.join(HERE, "selection.json")))["budgets"]
    rows = ["| 預算 | Attention 變體 | 位置規則 | 層順序 | 最強靜態 | F_sel EM | 最強靜態 EM | 差 |", "|" + "---|" * 8]
    for f in FR[1:-1]:
        s, e = sel[str(f)], S["per_budget"][str(f)]
        rows.append(f"| {pct(f)} | {s['F']} | {s['P']} | {s['I']} | {s['S']} | {e['Fsel']['em'][0]:.1f} | {e['Sbest']['em'][0]:.1f} | {d3(e['Fsel-Sbest']['em'])} |")
    return "\n".join(rows)


def cap_table():
    rows = ["| 目標 | seed | 目標值 | Attention MiB | Sink+Recent MiB | Layer-wise MiB | 省下（對 Sink+Recent，MiB） |", "|" + "---|" * 7]
    names = dict(static15="Static 15% 的品質", **{"u4-1": "Uniform 4-bit − 1 分", "u4-2": "Uniform 4-bit − 2 分"})
    for k in ("em", "f1"):
        for t, n in names.items():
            for seed in ("seed1", "seed2", "mean"):
                e = C[f"{seed} {k}:{t}"]
                rows.append(f"| {k.upper()}：{n} | {dict(seed1='1', seed2='2', mean='平均')[seed]} | {e['target']:.2f} | {e['mib']['F']} | "
                            f"{e['mib']['SR']} | {e['mib']['I']} | {d3(e['saving_F_vs_SR_mib'])} |")
    return "\n".join(rows)


H = S["headroom"]
def head_table():
    rows = ["| 平均預算 | 挑選目標 | 天真 Oracle（含運氣） | 交叉 Oracle | 打亂分配對照 | 隨機配置的交叉 Oracle |", "|" + "---|" * 6]
    for f in (0.05, 0.1, 0.15, 0.2, 0.3):
        for o in ("em", "kl"):
            a, r = H[f"F@{f}"][o + "-oracle:em"], H[f"E0@{f}"][o + "-oracle:em"]
            rows.append(f"| {pct(f)} | {o.upper()} | {d3(a['naive'])} | {d3(a['cross'])} | {d3(a['shuffled'])} | {d3(r['cross'])} |")
    return "\n".join(rows)


def pred_table():
    rows = ["| 平均預算 | 校準集訓練，EM 目標 | 校準集訓練，KL 目標 | 測試集 CV，EM | 測試集 CV，KL |", "|" + "---|" * 5]
    P = S["predictability"]
    for f in (0.05, 0.1, 0.15, 0.2, 0.3):
        rows.append(f"| {pct(f)} | " + " | ".join(d3(P[k][str(f)]["em"]) for k in ("calib:em", "calib:kl", "testcv:em", "testcv:kl")) + " |")
    return "\n".join(rows)


seed_rows = ["| 組（15%） | EM seed 1 | EM seed 2 | 差 [95% CI] | KL seed 1 → 2 |", "|---|---|---|---|---|"]
for n, lab in (("U4", "Uniform 4-bit"), ("U2", "Uniform 2-bit"), ("F@0.15", "Attention"), ("SR@0.15", "Sink+Recent"), ("I@0.15", "Static Layer-wise"), ("E0@0.15", "Random")):
    z = Z[n]
    seed_rows.append(f"| {lab} | {z['em_seed1']:.2f} | {z['em_seed2']:.2f} | {d3(z['seed2_minus_seed1'])} | {z['kl'][0]:.3f} → {z['kl'][1]:.3f} |")

sn, G = S["sensitivity"], S["gate_c_check"]
P = S["predictability"]["spearman_feature_vs_logkl_gain"]
tpl = open(os.path.join(HERE, "report_template.md")).read()
out = tpl
for k, v in dict(SEED="\n".join(seed_rows), METHODS1=method_table("1", (("F", "Attention"), ("SR", "Sink+Recent"), ("D", "Static Position"), ("I", "Static Layer-wise"), ("E0", "Random"))),
                 METHODS2=method_table("2", (("F", "Attention"), ("SR", "Sink+Recent"), ("I", "Static Layer-wise"), ("E0", "Random"))),
                 DIFF=diff_table(), SEL=sel_table(), CAP=cap_table(), HEAD=head_table(), PRED=pred_table(),
                 GC_MAIN=d3(G["main_run"]), GC_FULL=d3(G["full_batches"])).items():
    out = out.replace("{{" + k + "}}", v)
assert "{{" not in out
open(os.path.join(HERE, "RESULT_EXPLORE.md"), "w").write(out)
