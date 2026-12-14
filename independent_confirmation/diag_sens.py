"""One GPU.  Why the per-article Fisher table differs from the saved one: repeat the unchanged call and compare
(a) two identical calls in this process, (b) the split call against the joint call, (c) against the saved file, over 8
calibration articles, and the A mask built from the 8-article table.  -> results/diag_sens.json"""
import json
import os

import cworker as C
import torch

torch.set_grad_enabled(False)
e = C.E.Engine()
base = e.R
R = {s: C.rotation(e, base, s) for s in C.OLD}
load = lambda *p: torch.load(os.path.join(C.ROOT, *p), weights_only=False)
calib = load("work", "calib.pt")
rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
out = dict(repeat=[], split_vs_joint=[], vs_saved=[])
new, old = [], []
for i in range(8):
    C.W.check_gpu()
    a, b = (C.sensitivity(e, R, calib[i], i, C.OLD) for _ in range(2))
    c = C.sensitivity(e, R, calib[i], i, (777,))
    o = load("strong_static", "work", "sens", f"{i}.pt")
    out["repeat"].append(rel(a["fisher"], b["fisher"]))
    out["split_vs_joint"].append(rel(c["fisher"][0], a["fisher"][1]))
    out["vs_saved"].append(rel(a["fisher"], o["fisher"]))
    new.append(a)
    old.append(o)
out["A_mask_overlap_8_article_table"] = []
for si in range(2):
    na, B = 3757, 165
    m, n = (C.S.mask("headkv:fisher", na, B, C.S.tables(r, si)) for r in (new, old))
    out["A_mask_overlap_8_article_table"].append(float((m & n).sum() / m.sum()))
json.dump(out, open(os.path.join(C.HERE, "results", "diag_sens.json"), "w"), indent=1)
print(json.dumps(out))
