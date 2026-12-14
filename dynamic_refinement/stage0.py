"""Stage 0 (CPU only): questions about the existing calibration statistics.  Writes results/stage0.json."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "strong_static")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import masks as M  # noqa: E402
import sslib as S  # noqa: E402

SEEDS = (4242, 777)
rows = [torch.load(os.path.join(ROOT, "strong_static", "work", "sens", f"{i}.pt"), weights_only=False) for i in range(64)]
slot = lambda r, si: ((r[0] + 0) if False else None)


def per_slot(rs, si, key="fisher"):
    """mean benefit per token of each (layer, K/V, head) -> (32, 2, 8)"""
    num = sum(r[key][si] for r in rs).sum(1)
    return (num / sum(r["count"].sum() for r in rs)).numpy().reshape(32, 2, 8)


def rank(x):
    return np.argsort(np.argsort(x.ravel()))


corr = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
top = lambda a, n: set(np.argsort(-a.ravel())[:n].tolist())
out = {}
S4 = [per_slot(rows, si) for si in range(2)]
for si, seed in enumerate(SEEDS):
    f = S4[si]
    k, v = np.clip(f[:, 0], 0, None), np.clip(f[:, 1], 0, None)
    out[f"seed{seed}"] = dict(k_total_share=float(k.sum() / (k.sum() + v.sum())),
                              median_k_over_v_same_head=float(np.median(f[:, 0] / np.maximum(f[:, 1], 1e-12))),
                              negative_slots=int((f < 0).sum()),
                              top52_in_K=int(sum(i // 8 % 2 == 0 for i in top(f, 52))))
    rec = per_slot(rows, si, "recon")
    out[f"seed{seed}"]["recon_k_share"] = float(rec[:, 0].sum() / rec.sum())
out["across_seeds"] = dict(spearman_slot=corr(S4[0], S4[1]), spearman_head=corr(S4[0].sum(1), S4[1].sum(1)),
                           top52_overlap=len(top(S4[0], 52) & top(S4[1], 52)), top26_overlap=len(top(S4[0], 26) & top(S4[1], 26)))
out["split_half"] = {str(s): dict(spearman=corr(per_slot(rows[0::2], si), per_slot(rows[1::2], si)),
                                  top52_overlap=len(top(per_slot(rows[0::2], si), 52) & top(per_slot(rows[1::2], si), 52)))
                     for si, s in enumerate(SEEDS)}
# heads that are in the top 10 % (52 of 512 slots) for both seeds and both halves
stable = set(range(512))
for si in range(2):
    for half in (rows[0::2], rows[1::2]):
        stable &= top(per_slot(half, si), 52)
mean = (S4[0] + S4[1]) / 2
out["stable_top_slots"] = [dict(layer=i // 16, kv="KV"[i // 8 % 2], head=i % 8, benefit=float(mean.ravel()[i]),
                                share_of_total=float(mean.ravel()[i] / np.clip(mean, 0, None).sum()))
                           for i in sorted(stable, key=lambda i: -mean.ravel()[i])]
out["top52_share_of_benefit"] = float(np.sort(np.clip(mean, 0, None).ravel())[::-1][:52].sum() / np.clip(mean, 0, None).sum())

# overlap of Dynamic Attention and joint:full masks (calibration questions, saved attention of explore_budget/xcalib)
data = torch.load(os.path.join(ROOT, "work", "calib.pt"), weights_only=False)
tabs = torch.load(os.path.join(ROOT, "strong_static", "results", "tables.pt"), weights_only=False)["all"]
ov = {s: [] for s in SEEDS}
for i, a in enumerate(data):
    x = torch.load(os.path.join(ROOT, "explore_budget", "work", "xcalib", f"{i}.pt"), weights_only=False)
    na = x["na"]
    lmax = max(len(q["ids"]) for q in a["questions"])
    B = round(0.05 * (na + lmax)) - lmax
    st = [S.mask("joint:full", na, B, tabs[si]) for si in range(2)]
    for qi in range(len(a["questions"])):
        av = x["q"][qi]["att"].float()
        score = torch.tensor([float(av[lo:hi].mean()) for lo, hi in M.chunks(na)])
        d = M.take(M.chunk_order(score.argsort(descending=True, stable=True).tolist(), na), B, na)
        for si, s in enumerate(SEEDS):
            ov[s].append(float((st[si] & d).sum()) / (B * 512))
out["dynamic_vs_jointfull_cell_overlap"] = {str(s): float(np.mean(v)) for s, v in ov.items()}
json.dump(out, open(os.path.join(HERE, "results", "stage0.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
