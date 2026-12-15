"""CPU only, written AFTER the results were seen: descriptive extras for RESULT.md, not part of any rule.
Writes results/posthoc.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
import lcanalyze as A  # noqa: E402

df = pd.read_csv(os.path.join(A.RES, "per_question.csv"))
b, out = A.Boot(df), {}
for n in A.METHODS:  # same method, 16K minus 4K
    out[f"16k_minus_4k:{n}"] = {m: b.stat(b.arr("16k", m, n, "mean") - b.arr("4k", m, n, "mean")) for m in ("em", "f1")}
for c in ("4k", "16k"):
    for p, q in (("local", "u2"), ("local", "static"), ("u2", "u4")):
        out[f"{c}:{p}-{q}"] = {m: b.diff(c, m, p, q, "mean") for m in ("agree", "broke", "fixed")}
    kl = {n: float(np.nanmean(b.arr(c, "kl", n, "mean"))) for n in ("u2", "u4", "local", "static")}
    out[f"{c}:kl_recovery"] = {n: (kl["u2"] - kl[n]) / (kl["u2"] - kl["u4"]) for n in ("local", "static")}
# the KV formula must agree with src/export.kv_bytes (plus the layer-local metadata)
sys.path.insert(0, os.path.join(A.ROOT, "src"))
from export import kv_bytes  # noqa: E402

x = A.kv_parts("u4", 3700, 20, 10, 3700 * 512, 0)["kv_bytes"]
assert abs(x - (kv_bytes(3700, 3700, 20, 10, "u4"))) < 1
y = A.kv_parts("static", 3700, 20, 10, 165 * 512, 0)["kv_bytes"]
assert abs(y - (kv_bytes(3700, 165, 20, 10, "mixed") - np.ceil(3700 / 32) / 8)) < 1
out["kv_formula_matches_export"] = True
json.dump(out, open(os.path.join(A.RES, "posthoc.json"), "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v) if not isinstance(v, dict) else
          {m: [round(t, 2) for t in z] if isinstance(z, list) else round(z, 3) for m, z in v.items()})
