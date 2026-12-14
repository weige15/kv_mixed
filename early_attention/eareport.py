"""CPU only.  results/{summary.json,layers.csv,memory.json} + report_template.md -> RESULT_EARLY_ATTENTION.md"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: os.path.join(HERE, "results", f)
S = json.load(open(R("summary.json")))
MEM = json.load(open(R("memory.json")))
NAME = dict(A="A Static HeadKV", B="B Dynamic D (All-32)", C="C Layer-local", E4="D Early-4", E8="E Early-8",
            E16="F Early-16", U4="Uniform 4-bit", U2="Uniform 2-bit")
LAYERS = dict(A="0", B="32", C="每層只用自己（共 32）", E4="4", E8="8", E16="16")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def methods(g):
    t = S["sets"][g]["table"]
    return table(["方法", "兩 seed 平均 EM / F1 / KL", "seed 4242", "seed 777"],
                 [[NAME[m]] + [" / ".join([f"{t[m][v]['em'][0]:.2f}", f"{t[m][v]['f1'][0]:.2f}", f"{t[m][v]['kl'][0]:.3f}"])
                               for v in ("mean", "4242", "777")] for m in NAME if m in t])


def diffs(g, ref, views=("mean", "4242", "777")):
    d = S["sets"][g]["diffs"]
    f = lambda x, k=1, p=2: f"{k * x[0]:+.{p}f} [{k * x[1]:+.{p}f}, {k * x[2]:+.{p}f}]"
    rows = []
    for m in ("C", "E4", "E8", "E16") + (("B",) if ref == "A" else ()):
        for v in views:
            x = d[f"{m}-{ref}"][v]
            rows.append([f"{NAME[m]} − {ref}", "平均" if v == "mean" else v, f(x["em"]), f(x["f1"]), f(x["kl"], 1, 3),
                         f(x["kl_rel"], 100, 1)])
    return table(["比較", "seed", "EM", "F1", "KL", "KL 相對變化 %"], rows)


def alloc(g):
    a = S["sets"][g]["alloc"]
    lq = pd.read_csv(R("layers.csv")).set_index(["kind", "layers"])
    rank = dict(B=1.0, C=lq.loc["single"].spearman.mean(), **{f"E{n}": lq.loc[("cumulative", n)].spearman for n in (4, 8, 16)})
    chunk = dict(B=1.0, C=lq.loc["single"].chunk_overlap.mean(),
                 **{f"E{n}": lq.loc[("cumulative", n)].chunk_overlap for n in (4, 8, 16)})
    return table(["方法", "所需 attention 層數", "KV MiB", "metadata bytes", "4-bit cell", "答案覆蓋 K / V",
                  "與 B 的 cell 重疊", "K-high chunk 重疊 *", "chunk 排名 Spearman *"],
                 [[NAME[m], LAYERS[m], f"{a[m]['kv_bytes'] / 2 ** 20:.2f}", f"{a[m]['metadata_bytes']:.0f}",
                   f"{a[m]['cells']:,.0f}", f"{100 * a[m]['cover_k']:.1f}% / {100 * a[m]['cover_v']:.1f}%",
                   f"{100 * a[m]['overlap_b']:.1f}%", "–" if m == "A" else f"{100 * chunk[m]:.0f}%",
                   "–" if m == "A" else f"{rank[m]:.2f}"] for m in ("A", "B", "C", "E4", "E8", "E16")])


def per_layer():
    p = S["per_layer_alloc"]
    n = dict(calib=S["n"]["calib"], dev=S["n"]["dev128"])
    w = lambda k, l: sum(p[g]["C"][k][l] * n[g] for g in n) / sum(n.values())
    return table(["層", "C 答案覆蓋 K", "C 答案覆蓋 V", "C 與 B 重疊"],
                 [[str(l), f"{100 * w('cover_k', l):.0f}%", f"{100 * w('cover_v', l):.0f}%", f"{100 * w('overlap_b', l):.0f}%"]
                  for l in range(32)])


def layer_table(kind):
    x = pd.read_csv(R("layers.csv"))
    x = x[x.kind == kind].sort_values("layers")
    head = ["前 N 層" if kind == "cumulative" else "只用第 l 層", "cell 重疊", "chunk 重疊", "Spearman", "答案覆蓋 K", "答案覆蓋 V"]
    if kind == "single":
        head += ["同段落問題間排名相關", "不同段落問題間排名相關"]
    rows = []
    for r in x.itertuples():
        row = [str(r.layers), f"{100 * r.cell_overlap:.0f}%", f"{100 * r.chunk_overlap:.0f}%", f"{r.spearman:.2f}",
               f"{100 * r.cover_k:.0f}%", f"{100 * r.cover_v:.0f}%"]
        if kind == "single":
            row += [f"{r.same_paragraph:.2f}", f"{r.other_paragraph:.2f}"]
        rows.append(row)
    return table(head, rows)


def memory():
    m = MEM["methods"]
    extra = dict(U4="無", B="問題 attention probe 32 層＋壓縮後重跑問題", C="逐層交錯前向＋壓縮後重跑問題",
                 E4="問題 probe 4 層＋重跑問題", E8="問題 probe 8 層＋重跑問題", E16="問題 probe 16 層＋重跑問題")
    return table(["方法", "最終 KV MiB", "需同時保留的全精度文章 KV MiB", "理論 KV 峰值 MiB", "比 All-32 少暫存 MiB",
                  "metadata bytes", "chunk 分數緩衝 bytes", "額外 pass"],
                 [[NAME[k], f"{v['final_kv_mib']:.1f}", f"{v['full_precision_kv_held_mib']:.1f}", f"{v['peak_kv_mib']:.1f}",
                   f"{v['saved_vs_all32_mib']:.0f}", f"{v['metadata_bytes']:.0f}", f"{v['chunk_score_buffer_bytes']:,}", extra[k]]
                  for k, v in m.items()])


big = "test512"
out = open(os.path.join(HERE, "report_template.md")).read()
for key, val in dict(M512=methods(big), M128=methods("dev128"), MCAL=methods("calib"), B512=diffs(big, "B"),
                     A512=diffs(big, "A"), B128=diffs("dev128", "B", ("mean",)), A128=diffs("dev128", "A", ("mean",)),
                     BCAL=diffs("calib", "B", ("mean",)), ACAL=diffs("calib", "A", ("mean",)), ALLOC=alloc(big),
                     PERLAYER=per_layer(), CUM=layer_table("cumulative"), SINGLE=layer_table("single"), MEM=memory()).items():
    out = out.replace("{{%s}}" % key, val)
assert "{{" not in out
open(os.path.join(HERE, "RESULT_EARLY_ATTENTION.md"), "w").write(out)
