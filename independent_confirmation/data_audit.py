"""CPU only, run before any confirmation inference.  (1) Which SQuAD titles the kv_mixed article sets touch.
(2) What is left in the validation split.  (3) Expected precision of D - A etc. from the saved dynamic-refinement
per-question results.  Writes results/data_audit.json."""
import glob
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HUB = os.path.expanduser("~/.cache/huggingface/hub")
SQUAD = f"{HUB}/datasets--rajpurkar--squad/snapshots/*/plain_text/"
tok = AutoTokenizer.from_pretrained(glob.glob(f"{HUB}/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0])
read = lambda s: pd.read_parquet(glob.glob(SQUAD + s + "-*.parquet")[0])
tr, va = read("train"), read("validation")
out = {}

# ---- train: every paragraph inside an article is encoded as " " + context, so match token ids
title = {}
for t, c in zip(tr.title, tr.context):
    title.setdefault(c, t)
keys = {}
for c, i in zip(title, tok([" " + c for c in title], add_special_tokens=False)["input_ids"]):
    keys.setdefault(tuple(i[:12]), []).append((i, c))
used, slots = set(), 0
for f in ("work/calib.pt", "work/test.pt", "dynamic_refinement/work/calib_extra.pt"):
    for a in torch.load(os.path.join(ROOT, f), weights_only=False):
        ids, slots = a["ids"], slots + a["n_docs"]
        for j in range(len(ids) - 11):
            for i, c in keys.get(tuple(ids[j:j + 12]), ()):
                if ids[j:j + len(i)] == i:
                    used.add(c)
touched = {title[c] for c in used}
out["train"] = dict(titles=len(set(title.values())), paragraphs=len(title), document_slots=slots, paragraphs_used=len(used),
                    titles_touched=len(touched), paragraphs_in_untouched_titles=sum(t not in touched for t in title.values()))

# ---- never-used train paragraphs outside the calibration titles (paragraph-level isolation only; titles were seen)
names = sorted(set(title.values()))
random.Random(2026).shuffle(names)
calib_titles = set(names[:len(names) // 6])
left = [c for c, t in title.items() if t not in calib_titles and c not in used]
ltok = sum(len(x) + 6 for x in tok(left, add_special_tokens=False)["input_ids"])
out["train_unused_paragraphs_noncalib_titles"] = dict(paragraphs=len(left), titles=len({title[c] for c in left}), tokens=ltok,
                                                      max_disjoint_articles=ltok // 3650)

# ---- validation
ctx = list(dict.fromkeys(va.context))
lens = [len(x) + 6 for x in tok(ctx, add_special_tokens=False)["input_ids"]]
tl = [len(x) + 6 for x in tok(list(title), add_special_tokens=False)["input_ids"]]
qlen = lambda d: float(d.question.str.split().str.len().mean())
alen = lambda d: float(np.mean([len(a["text"][0].split()) for a in d.answers]))
out["validation"] = dict(titles=int(va.title.nunique()), paragraphs=len(ctx), tokens=sum(lens),
                         max_disjoint_articles=sum(lens) // 3650, shared_titles_with_train=len(set(va.title) & set(tr.title)),
                         shared_contexts=len(set(va.context) & set(tr.context)),
                         shared_questions=len(set(va.question.str.strip()) & set(tr.question.str.strip())),
                         mean_paragraph_tokens=[float(np.mean(lens)), float(np.mean(tl))],
                         mean_question_words=[qlen(va), qlen(tr)], mean_answer_words=[alen(va), alen(tr)],
                         gold_answers_per_question=float(np.mean([len(set(a["text"])) for a in va.answers])))

# ---- validation paragraphs sampled by the MoE-routing project (moe_router/tasks.py, another study)
rows = va.to_dict("records")
of = {r["context"]: r["title"] for r in rows}
idx = list(range(len(rows)))
random.Random(20261214).shuffle(idx)
moe = set()
for i in idx[:216]:
    r = rows[i]
    moe.update(random.Random(f"20261214/{r['id']}").sample([c for c in ctx if c != r["context"]], 9) + [r["context"]])
out["moe_router_on_validation"] = dict(paragraphs=len(moe), titles=len({of[c] for c in moe}))

# ---- precision: per article d[a, s] from the saved runs (2 seeds); 3 seeds assumed to shrink only the within part
p = pd.read_csv(os.path.join(ROOT, "dynamic_refinement", "results", "per_sample_test.csv"))
g = p.groupby(["method", "seed", "article"])[["em", "f1"]].mean() * 100
rng = np.random.default_rng(0)
out["precision"] = {}
for name, a, b in (("D-A", "D", "A"), ("C-A", "C", "A"), ("D-Dyn", "D", "Dyn"), ("D-U4", "D", "U4")):
    for m in ("em", "f1"):
        d = np.stack([(g.loc[a, s][m] - g.loc[b, s][m]).to_numpy() for s in (4242, 777)])
        within = ((d[0] - d[1]) ** 2).mean() / 2
        between = max(d.mean(0).var(ddof=1) - within / 2, 0)
        sd = float(np.sqrt(between + within / 3))
        r = dict(mean_2seeds=float(d.mean()), sd_article_3seeds=sd, n_for_80pct_power_2pt=int(np.ceil((2.8016 * sd / 2) ** 2)),
                 at_n={})
        for n in (64, 94, 128, 256, 384, 512):
            se = sd / np.sqrt(n)
            z = 2 / se - 1.96
            r["at_n"][n] = dict(ci_half_width=float(1.96 * se), power_2pt=float(0.5 * (1 + __import__("math").erf(z / 2 ** 0.5))))
        out["precision"][f"{name} {m}"] = r
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "data_audit.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
