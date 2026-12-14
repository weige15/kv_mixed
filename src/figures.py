"""PNG figures from work/summary.json and results/extra.json.  Run with a python that has matplotlib."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
S = json.load(open(os.path.join(ROOT, "work", "summary.json")))
X = json.load(open(os.path.join(OUT, "extra.json")))
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
NAMES = dict(U4="A uniform 4", U2="B uniform 2", SR="C sink+recent", D="D static position", E="E random", E0="E random",
             F="F attention", G="G swapped", G_diff0="G swapped", G_same="G same-para swap", H="H Gold Evidence Heuristic",
             I="I static layer", Fprev="previous attention rule")


def bars(ax, arms, src, metric, title):
    y = np.arange(len(arms))
    v = np.array([src[a][metric] for a in arms])
    ax.barh(y, v[:, 0], height=0.62, color=BLUE, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=dict(ecolor=INK, lw=1))
    for i, row in enumerate(v):
        ax.text(row[2] + 0.4, i, f"{row[0]:.1f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [NAMES[a] for a in arms])
    ax.invert_yaxis()
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlim(0, v[:, 2].max() * 1.12)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
bars(ax[0], ["U4", "U2", "SR", "D", "E", "F", "G", "H", "I"], S["arms"], "em", "Primary: compress after prefill. Exact Match (%)")
bars(ax[1], ["U4", "U2", "SR", "D", "E0", "F", "G_diff0", "H", "I"], X["reprefill"]["arms"], "em",
     f"Re-prefill timing, partial: {X['n_reprefill']} articles. Exact Match (%)")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_arms.png"))

fig, ax = plt.subplots(figsize=(8, 3.4))
for k, (src, color, label, off) in enumerate(((S["gates"], BLUE, "primary", -0.14), (X["reprefill"]["gates"], ORANGE, f"re-prefill (partial, {X['n_reprefill']} articles)", 0.14))):
    for i, g in enumerate("ABCD"):
        v = src[g]
        ax.errorbar(v["mean"], i + off, xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], fmt="o", color=color, ms=6,
                    label=label if i == 0 else None)
        ax.plot([v["thresh"]] * 2, [i - 0.35, i + 0.35], color=INK, lw=1.5, ls=":")
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(range(4), [f"Gate {g}: {S['gates'][g]['pair']}" for g in "ABCD"])
ax.invert_yaxis()
ax.set_xlabel("paired difference in Exact Match, points (95% CI); dotted = threshold")
ax.legend(frameon=False, loc="best")
ax.xaxis.grid(True, color=GRID)
fig.savefig(os.path.join(OUT, "fig2_gates.png"))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
for a, (metric, label) in zip(ax, (("em", "Exact Match (%)"), ("kl", "KL to exact KV (lower is better)"))):
    for k, (kind, title) in enumerate((("diff", "evidence in another paragraph"), ("same", "evidence in same paragraph"))):
        for j, (which, color) in enumerate((("own", BLUE), ("swapped", ORANGE))):
            m, lo, hi = X["swap"][kind][which][metric]
            a.bar(k + (j - 0.5) * 0.36, m, width=0.34, color=color, yerr=[[m - lo], [hi - m]], error_kw=dict(ecolor=INK, lw=1),
                  label=("own question's mask" if which == "own" else "swapped mask") if k == 0 else None)
            a.text(k + (j - 0.5) * 0.36, hi, f"{m:.3f}" if metric == "kl" else f"{m:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks([0, 1], ["other paragraph", "same paragraph"])
    a.set_title(label, loc="left", color=INK)
    a.yaxis.grid(True, color=GRID)
    a.set_axisbelow(True)
    a.margins(y=0.15)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right")
fig.suptitle("Question swap: donor question's evidence is in the ...", color=INK, x=0.01, ha="left")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_swap.png"))

fr = [0.05, 0.10, 0.15, 0.25, 0.40]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (metric, label) in zip(ax, (("em", "Exact Match (%)"), ("kl", "KL to exact KV, log scale"))):
    for n, color, mk in (("SR", YELLOW, "s"), ("D", ORANGE, "o"), ("E0", MAGENTA, "v"), ("F", BLUE, "o"), ("H", GREEN, "^"), ("I", AQUA, "D")):
        a.plot([100 * f for f in fr], [X["sweep"][n][str(f)][metric][0] for f in fr], color=color, marker=mk, lw=2, ms=6, label=NAMES[n])
    for n, ls in (("U4", "--"), ("U2", ":")):
        v = X["sweep_ref"][n][metric][0]
        a.axhline(v, color=MUTED, ls=ls, lw=1.2, label=NAMES[n])
    a.set_xlabel("4-bit budget, % of prompt tokens")
    a.set_title(label, loc="left", color=INK)
    a.yaxis.grid(True, color=GRID)
ax[1].set_yscale("log")
ax[1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_budget.png"))

fig, axes = plt.subplots(3, 1, figsize=(11, 5.6))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f2f6fc", BLUE, "#0b2e5c"])
for ax, art in zip(axes, X["heatmap"]):
    M = np.array([r["chunk"] for r in art["rows"]])
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for i, r in enumerate(art["rows"]):
        lo, hi = r["span"]
        ax.add_patch(plt.Rectangle((lo // 32 - 0.5, i - 0.45), (hi - 1) // 32 - lo // 32 + 1, 0.9, fill=False, ec=ORANGE, lw=1.6))
        for c in sorted({t // 32 for t in r["ans"]}):
            ax.plot(c, i, marker="x", color=ORANGE, ms=6, mew=1.8)
    ax.set_yticks(range(4), [f"Q{i + 1}" for i in range(4)])
    ax.set_title(f"test article {art['article']}", loc="left", color=INK, fontsize=10)
    ax.set_xticks(range(0, M.shape[1], 10))
axes[-1].set_xlabel("article chunk (32 tokens).  Orange box = evidence paragraph, x = answer chunk")
plt.tight_layout()
fig.colorbar(im, ax=axes, shrink=0.6, label="share of chunk kept at 4 bit (F attention)")
fig.savefig(os.path.join(OUT, "fig5_heatmap.png"))
print("ok")
