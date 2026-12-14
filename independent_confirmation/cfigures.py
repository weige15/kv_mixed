"""results/summary.json -> results/fig_methods.png (each method, each seed) and results/fig_diffs.png (paired differences
with 95 % CI).  Run with ../work/figenv/bin/python (matplotlib)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
S = json.load(open(os.path.join(RES, "summary.json")))
SEEDS = ("13007", "27183", "59359")
METHODS = dict(A="A  Static HeadKV", B="B  Dynamic", C="C  K-only", D="D  K/V 75/25", U="U  Uniform 4-bit")
SETS = dict(combined="Combined", validation="Validation", train_unused="Train unused")
METRICS = dict(em="EM (%)", f1="F1 (%)", kl="KL")
SERIES = ("#257de0", "#f47230", "#00b894")  # reference palette slots 1-3
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False})


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.invert_yaxis()


def methods():
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharey=True, sharex="col")
    for r, (s, set_name) in enumerate(SETS.items()):
        for c, (k, label) in enumerate(METRICS.items()):
            ax = axes[r, c]
            for y, m in enumerate(METHODS):
                t = S["table"][s][m]
                for j, (seed, colour, mark) in enumerate(zip(SEEDS, SERIES, "os^")):
                    ax.plot(t[seed][k][0], y + (j - 1) * 0.2, mark, ms=6, color=colour, mec="white", mew=0.8,
                            label=f"seed {seed}" if r == c == y == 0 else None)
                ax.plot([t["mean"][k][0]] * 2, [y - 0.36, y + 0.36], color=INK, lw=1.6,
                        label="3-seed mean" if r == c == y == 0 else None)
            style(ax) if c == 0 else (ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True), ax.tick_params(length=0))
            ax.set_yticks(range(len(METHODS)), METHODS.values())
            if r == 0:
                ax.set_title(label, color=INK, fontsize=10)
        n = S["n_articles"] if s == "combined" else S["n_by_source"][s]
        axes[r, 2].text(1.04, 0.5, f"{set_name}\n{n} articles", transform=axes[r, 2].transAxes, va="center", color=MUTED)
    fig.legend(loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 0.98, 0.95))
    fig.savefig(os.path.join(RES, "fig_methods.png"), dpi=160)


def diffs():
    names = {"D-A": "D − A  (primary)", "C-A": "C − A", "D-B": "D − B", "B-A": "B − A", "D-U": "D − U", "C-U": "C − U"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 5.2), sharey=True)
    for ax, (k, label) in zip(axes, dict(em="EM difference (points)", f1="F1 difference (points)", kl="KL difference").items()):
        ax.axvline(0, color=MUTED, lw=1)
        for y, c in enumerate(names):
            for j, ((s, set_name), colour, mark) in enumerate(zip(SETS.items(), SERIES, "os^")):
                point, lo, hi = S["diffs"][s]["title"][c]["mean"][k]
                yy = y + (j - 1) * 0.24
                ax.plot([lo, hi], [yy, yy], color=colour, lw=2, solid_capstyle="round")
                ax.plot(point, yy, mark, ms=6, color=colour, mec="white", mew=0.8, label=set_name if y == 0 else None)
        style(ax)
        ax.set_title(label, color=INK, fontsize=10)
        ax.set_yticks(range(len(names)), names.values())
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(0.5, 0.01, "3-seed mean; 95 % CI from the source-stratified bootstrap over article titles", ha="center",
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(os.path.join(RES, "fig_diffs.png"), dpi=160)


methods()
diffs()
