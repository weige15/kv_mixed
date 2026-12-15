"""One GPU (started by lclaunch.py).  MODE=pilot: first 4 articles at 16K and 4K plus the checks of PLAN.md section 5 ->
results/probe.json (no quality numbers printed).  MODE=run: jobs in order (16K articles, then the 4K batch-1 rerun), one
file each, lock files, resumable.  Quantiser, attention, masks, decode and metrics are imported unchanged; the only new
thing is where the article KV lives (CPU RAM, moved to the GPU one arm at a time, batch 1)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [HERE, os.path.join(ROOT, "single_pass_check")]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import spworker as SP  # noqa: E402  (-> ... -> worker, which claims the GPU before loading anything)
import engine as E  # noqa: E402
import worker as W  # noqa: E402
import ealib as L  # noqa: E402
import drlib as D  # noqa: E402
import sslib as S  # noqa: E402
from transformers import DynamicCache  # noqa: E402

SEEDS = SP.SEEDS
FRAC = 0.05
ARMS = ("exact", "u2", "u4", "static", "local")
PILOT = 4


def prefill(e, R, ids):
    """engine.prefill_article for both rotations at once, everything stored on the CPU"""
    ids = torch.tensor(ids, device=e.dev)[None]
    na = ids.shape[1]
    e.capture = {}
    e.model.model(ids, use_cache=False)
    raw, e.capture = e.capture, None
    cos, sin = e.rope(torch.arange(na, device=e.dev))
    exact, quant = [], [{4: [], 2: []} for _ in SEEDS]
    keep = lambda k, v: (e.heads(e.rotate(k.view(na, E.NKV, E.HD), cos, sin).to(k.dtype).flatten(-2)).cpu(),
                         e.heads(v).cpu())
    for l in range(E.NL):
        k, v = raw.pop((l, "k"))[0], raw.pop((l, "v"))[0]
        exact.append(keep(k, v))
        for si in range(len(SEEDS)):
            e.R = R[si]
            for bits in (4, 2):
                qk, qv = e.quant((l, "k"), k, bits), e.quant((l, "v"), v, bits)
                qk[0], qv[0] = k[0], v[0]
                quant[si][bits].append(keep(qk, qv))
    return na, exact, quant


def arm_cache(e, kind, exact, quant, qkv, mask):
    """one arm, batch 1; mask (32, 2, 8, Na) only for the mixed arms"""
    c = DynamicCache()
    mask = None if mask is None else mask.to(e.dev)
    for l in range(E.NL):
        out = []
        for kv in (0, 1):
            if kind == "exact":
                a = exact[l][kv].to(e.dev)
            elif kind in ("u2", "u4"):
                a = quant[2 if kind == "u2" else 4][l][kv].to(e.dev)
            else:
                a = torch.where(mask[l, kv][None, :, :, None], quant[4][l][kv].to(e.dev), quant[2][l][kv].to(e.dev))
            out.append(torch.cat([a, qkv[l][kv]], 2))
        c.update(out[0], out[1], l)
    return c


def question_pass(e, exact_gpu, na, q):
    """attention scores and the exact question forward -> (chunk scores, raw k/v, exact cache entries, first logits, cache)"""
    per_layer = D.head_attention(e, dict(na=na, exact=exact_gpu), q["ids"], q["text"]).sum(1).cpu()
    cache = DynamicCache()
    for l, (k, v) in enumerate(exact_gpu):
        cache.update(k, v, l)
    e.capture = {}
    h = e._run(torch.tensor(q["ids"], device=e.dev)[None], cache)
    raw, e.capture = e.capture, None
    own = [(c.keys[:, :, na:].clone(), c.values[:, :, na:].clone()) for c in cache.layers]
    return L.chunk_scores(per_layer, na), raw, own, e.model.lm_head(h[:, -1]), cache


def evaluate_article(e, R, a, tabs, check=None):
    """a = dict(ids, questions).  check: dict filled with the pilot comparisons (checks 1 and 2)"""
    t0 = time.time()
    na, exact, quant = prefill(e, R, a["ids"])
    B = W.budget(a, FRAC)
    exact_gpu = [(k.to(e.dev), v.to(e.dev)) for k, v in exact]
    ctx = []
    for q in a["questions"]:
        scores, raw, own, first, cache = question_pass(e, exact_gpu, na, q)
        direct = None
        if check is not None:
            rebuilt = SP.question_kv(e, raw, na, len(q["ids"]), None)
            for (x, y), (p, r) in zip(own, rebuilt):
                for u, v in ((x, p), (y, r)):
                    check["qkv_max_diff"] = max(check["qkv_max_diff"],
                                                float((u.float() - v.float()).abs().max() / u.float().abs().max()))
            direct, _ = SP.decode(e, cache, first, 1, False)
        del cache
        ctx.append(dict(scores=scores, raw=raw, own=own, first=first, direct=direct))
    del exact_gpu
    out = dict(na=na, B=B, meta_local=L.meta_bytes(na, 64), seed={})
    exact_res = []
    for si, seed in enumerate(SEEDS):
        e.R = R[si]
        static = S.mask("headkv:fisher", na, B, tabs["all"][si])
        qs = []
        for qi, (q, x) in enumerate(zip(a["questions"], ctx)):
            qkv = SP.question_kv(e, x["raw"], na, len(q["ids"]), 4)
            masks = dict(static=static, local=L.layer_local_mask(x["scores"], B, na))
            cells = dict(u2=0, u4=na * 512, static=int(masks["static"].sum()), local=int(masks["local"].sum()))
            assert cells["static"] == B * 512 and cells["local"] == B * 512 - L.trim_count(na), cells
            res = {}
            for n in ARMS:
                if n == "exact" and si:  # the exact arm does not depend on the rotation
                    res[n] = exact_res[qi][0]
                    continue
                hi = n != "exact"
                cache = arm_cache(e, n, exact, quant[si], x["own"] if n == "exact" else qkv, masks.get(n))
                lp = SP.forced(e, W.clone(cache), q["gold"], x["first"], 1, hi)
                pred, toks = SP.decode(e, cache, x["first"], 1, hi)
                del cache
                if n == "exact":
                    teacher = lp[0]
                    exact_res.append((SP.record(q, pred, toks, teacher, lp)[0], teacher))
                    res[n] = exact_res[qi][0]
                    if check is not None:
                        check["exact_pred_differ"] += pred != x["direct"]
                else:
                    res[n] = SP.record(q, pred, toks, exact_res[qi][1], lp)[0]
                    res[n]["cells"] = cells[n]
            qs.append(dict(res=res, lq=len(q["ids"]), ngold=len(q["gold"]), scores=x["scores"].float(),
                           first=int(x["first"].argmax(-1))))
        out["seed"][seed] = qs
    e.R = R[0]
    out["seconds"] = time.time() - t0
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return out


def save(out, path):
    torch.save(out, path + ".tmp")
    os.replace(path + ".tmp", path + ".pt")


def compare_4k(out, i, c):
    """pilot check 3: this code (batch 1) against the saved Stage 1.5 results (batch 6)"""
    old = torch.load(os.path.join(ROOT, "single_pass_check", "work", "run", f"{i}.pt"), weights_only=False)
    stage1 = torch.load(os.path.join(ROOT, "early_attention", "work", "test", f"{i}.pt"), weights_only=False)
    for seed in SEEDS:
        for qi, x in enumerate(out["seed"][seed]):
            y = old["seed"][seed][qi]["res"]
            c["scores_differ"] += not torch.equal(x["scores"], stage1["seed"][seed][qi]["scores"])
            c["cells_differ"] += any(x["res"][n]["cells"] != y[n]["cells"] for n in ("u2", "u4", "static", "local"))
            c["exact_pred_differ_4k"] += x["res"]["exact"]["pred"] != y["exact"]["pred"]
            for n in ARMS[1:]:
                c["quant_pairs"] += 1
                c["quant_pred_same"] += x["res"][n]["pred"] == y[n]["pred"]
                c["quant_abs_dkl_sum"] += abs(float(torch.tensor(x["res"][n]["kl"][1:] or [0.]).mean())
                                              - float(torch.tensor(y[n]["kl"][1:] or [0.]).mean()))


def main():
    torch.set_grad_enabled(False)
    deadline = float(os.environ["DEADLINE"])
    long = torch.load(os.path.join(OUT, "long16k.pt"), weights_only=False)
    short = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    tabs = torch.load(os.path.join(ROOT, "dynamic_refinement", "work", "tables.pt"), weights_only=False)
    e = E.Engine()
    R = SP.SW.rotations(e)
    for d in ("run16k", "run4k"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    if os.environ["MODE"] == "pilot":
        c = dict(qkv_max_diff=0.0, exact_pred_differ=0, scores_differ=0, cells_differ=0, exact_pred_differ_4k=0,
                 quant_pairs=0, quant_pred_same=0, quant_abs_dkl_sum=0.0, sec16=[], sec4=[], peak_gib=0.0)
        for a in long[:PILOT]:
            i = a["index"]
            W.check_gpu()
            out = evaluate_article(e, R, a, tabs, c)
            save(out, f"{OUT}/run16k/{i}")
            c["sec16"].append(out["seconds"])
            W.check_gpu()
            out4 = evaluate_article(e, R, short[i], tabs)
            save(out4, f"{OUT}/run4k/{i}")
            compare_4k(out4, i, c)
            c["sec4"].append(out4["seconds"])
            c["peak_gib"] = max(c["peak_gib"], out["peak_gib"])
            print(f"pilot article {i}: 16K {out['seconds']:.1f}s 4K {out4['seconds']:.1f}s peak {out['peak_gib']:.1f}G",
                  flush=True)
        c["quant_pred_agreement"] = c["quant_pred_same"] / c["quant_pairs"]
        c["quant_mean_abs_dkl"] = c.pop("quant_abs_dkl_sum") / c["quant_pairs"]
        c["passed"] = bool(c["qkv_max_diff"] < 1e-2 and c["exact_pred_differ"] == 0 and c["scores_differ"] == 0
                           and c["cells_differ"] == 0 and c["exact_pred_differ_4k"] == 0
                           and c["quant_pred_agreement"] >= .9 and c["peak_gib"] < 24)
        json.dump(c, open(os.path.join(HERE, "results", "probe.json"), "w"), indent=1)
        print(json.dumps(c, indent=1), flush=True)
        return
    n = json.load(open(os.path.join(OUT, "n.json")))["n"]
    jobs = [("run16k", a["index"], a) for a in long[:n]] + [("run4k", a["index"], short[a["index"]]) for a in long[:n]]
    for d, i, a in jobs:
        path = f"{OUT}/{d}/{i}"
        if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
            continue
        if time.time() > deadline:
            os.remove(path + ".lock")
            return
        W.check_gpu()
        out = evaluate_article(e, R, a, tabs)
        save(out, path)
        os.remove(path + ".lock")
        print(f"{d} article {i} {out['seconds']:.1f}s peak {out['peak_gib']:.1f}G", flush=True)


if __name__ == "__main__":
    main()
