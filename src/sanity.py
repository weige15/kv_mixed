"""Harness checks on one calibration article (GPU): cache construction, mask semantics, first-token effect."""
import time

import torch

import worker as W

torch.set_grad_enabled(False)
a = torch.load(W.os.path.join(W.WORK, "calib.pt"), weights_only=False)[0]
R = W.Runner()
e = R.e
t0 = time.time()
art = e.prefill_article(a["ids"])
print("prefill", time.time() - t0)
na, q = art["na"], a["questions"][0]
# 1. hand-built exact cache reproduces the model's own full forward
full = torch.tensor(a["ids"] + q["ids"], device="cuda")[None]
ref = torch.log_softmax(e.model(full).logits[0, -1].float(), -1)
mine = R.teacher(art, q)[0]
print("1 exact cache vs full forward, max |dlogp|:", float((ref.exp() * (ref - mine)).sum()), "(KL)")
# 2. all-4 from the hand-built cache vs hooks quantising a re-run article: the two timings differ
B = W.budget(a)
arms = {"U4": W.uniform(na, True), "U2": W.uniform(na, False), "SR": W.M.sink_recent(B, na), "SR2": W.M.sink_recent(B, na).clone()}
t0 = time.time()
r = R.evaluate(art, q, R.teacher(art, q), arms)
print("2", r, time.time() - t0)
t0 = time.time()
r2 = R.evaluate(art, q, R.teacher(art, q), arms, builder=lambda ms: e.cache_reprefill(a["ids"], ms), batch=4)
print("3 reprefill", r2, time.time() - t0)
att = e.attention(art, q["ids"])
print("4 attention row sums (heads x layers = 512, minus mass on question tokens):", att.sum((0, 2))[:4].tolist())
for v in ("block-all-chunk", "last-upper-token"):
    m = W.M.attention(att, v, B, q["text"])
    print(v, "answer covered", float(m[torch.tensor(q["ans_tok"])].float().mean()))
print("answer", q["answer"], "| teacher", R.teacher_answer(art, q))
print("tail", art["tail"].sum((0, 2))[-3:].tolist(), "peak", torch.cuda.max_memory_allocated() / 2 ** 30)
