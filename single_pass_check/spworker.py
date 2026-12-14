"""One GPU (started by splaunch.py).  MODE=pilot: the first 8 articles plus the checks of PLAN.md section 8 ->
results/probe.json (no quality numbers printed).  MODE=run: the first N articles of dev128, one file each, lock files,
resumable.  Quantiser, masks, metrics are imported unchanged; only work/test.pt and saved exploratory results are read."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
EA = os.path.join(ROOT, "early_attention")
sys.path[:0] = [HERE, EA]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import eaworker as EW  # noqa: E402  (-> ... -> worker, which claims the GPU before loading anything)
import engine as E  # noqa: E402
import worker as W  # noqa: E402
import ealib as L  # noqa: E402
from transformers import DynamicCache  # noqa: E402

SW = EW.SW
SEEDS = EW.SEEDS
QUANT = ("u2", "u4", "static", "dynamic", "local")
ARM_OF = dict(static="A", dynamic="D", local="C")  # Stage 1 names
PILOT = 8


# ------------------------------------------------------------------------------------------------ single pass
def exact_question(e, art, q):
    """exact question forward on the exact article cache -> (full exact cache, raw k/v of the question, first logits)"""
    cache = e.cache(art, None)
    e.capture = {}
    h = e._run(torch.tensor(q["ids"], device=e.dev)[None], cache)
    raw, e.capture = e.capture, None
    return cache, raw, e.model.lm_head(h[:, -1])


def question_kv(e, raw, na, lq, bits):
    """the question's cache entries from its raw projection outputs; bits None = no quantisation"""
    cos, sin = e.rope(torch.arange(na, na + lq, device=e.dev))
    out = []
    for l in range(E.NL):
        k, v = raw[l, "k"][0], raw[l, "v"][0]
        if bits:
            k, v = e.quant((l, "k"), k, bits), e.quant((l, "v"), v, bits)
        rk = e.rotate(k.reshape(lq, E.NKV, E.HD), cos, sin).to(k.dtype)
        out.append((e.heads(rk.flatten(-2)), e.heads(v)))
    return out


def arm_cache(art, qkv, masks):
    """masks (B, 32, 2, 8, Na): article per mask, question entries appended (same for every arm)"""
    c = DynamicCache()
    for l in range(E.NL):
        out = []
        for kv in (0, 1):
            a = torch.where(masks[:, l, kv, :, :, None], art[4][l][kv], art[2][l][kv])
            out.append(torch.cat([a, qkv[l][kv].expand(len(a), -1, -1, -1)], 2))
        c.update(out[0], out[1], l)
    return c


def decode(e, cache, first, batch, hi):
    """Engine.generate with the first step replaced by the shared prefill logits"""
    nxt = first.argmax(-1).expand(batch)
    e.mode = "hi" if hi else None
    out, done = [[] for _ in range(batch)], [False] * batch
    for step in range(E.MAX_NEW):
        if step:
            nxt = e.model.lm_head(e._run(nxt[:, None], cache)[:, -1]).argmax(-1)
        for b, t in enumerate(nxt.tolist()):
            if not done[b]:
                if t in E.EOS:
                    done[b] = True
                else:
                    out[b].append(t)
                    done[b] = "\n" in e.tok.decode(out[b]).lstrip()
        if all(done):
            break
    e.mode = None
    return [e.tok.decode(o).strip().split("\n")[0].strip() for o in out], out


def forced(e, cache, gold, first, batch, hi):
    """log-probs (batch, len(gold), vocab); position 0 = the shared prefill logits"""
    lp = torch.log_softmax(first.float(), -1)[:, None].expand(batch, -1, -1)
    if len(gold) == 1:
        return lp
    e.mode = "hi" if hi else None
    h = e._run(torch.tensor(gold[:-1], device=e.dev)[None].expand(batch, -1), cache)
    e.mode = None
    return torch.cat([lp, torch.log_softmax(e.model.lm_head(h).float(), -1)], 1)


def per_position(teacher, lp, gold):
    kl = (teacher.exp() * (teacher - lp)).sum(-1)
    top1 = lp.argmax(-1) == torch.tensor(gold, device=lp.device)
    return kl.cpu().tolist(), top1.float().cpu().tolist()


def record(q, pred, toks, teacher, lp):
    kl, top1 = per_position(teacher, lp, q["gold"])
    out = []
    for p, t, k, g in zip(pred, toks, kl, top1):
        em, f1 = W.em_f1(p, q["answer"])
        out.append(dict(pred=p, toks=t, em=em, f1=f1, kl=k, top1=g))
    return out


# ------------------------------------------------------------------------------------------------ one article
def evaluate_article(e, R, a, index, tabs, saved):
    out = dict(seed={})
    exact, atts, old_teacher = [], [], []
    for si, seed in enumerate(SEEDS):
        e.R = R[si]
        art = e.prefill_article(a["ids"])
        na, B, lq_of = art["na"], W.budget(a, EW.FRAC), lambda q: len(q["ids"])
        if not exact:  # exact cache: independent of the rotation
            for q in a["questions"]:
                cache, raw, first = exact_question(e, art, q)
                pred, toks = decode(e, W.clone(cache), first, 1, False)
                lp = forced(e, W.clone(cache), q["gold"], first, 1, False)
                exact.append(dict(raw=raw, first=first, teacher=lp[0], res=record(q, pred, toks, lp[0], lp)[0]))
                old_teacher.append(e.forced(e.cache(art, None), q["ids"], q["gold"], 1, False)[0])
                atts.append(EW.attention_of(e, art, q))
                del cache
        qs = []
        for qi, q in enumerate(a["questions"]):
            av, per_layer = atts[qi]
            arms, scores = EW.masks_of(a, q, na, av, per_layer, tabs, si, "all")
            x = exact[qi]
            old = saved["seed"][seed][qi]
            masks = {n: arms[ARM_OF[n]] for n in ARM_OF}
            masks["u2"] = torch.zeros_like(masks["static"])
            masks["u4"] = torch.ones_like(masks["static"])
            cells = B * 512
            for n in ARM_OF:
                assert int(masks[n].sum()) == cells - (L.trim_count(na) if n == "local" else 0), n
            ms = torch.stack([masks[n] for n in QUANT] + [masks[QUANT[-1]]]).to(e.dev)  # batch 6, last one padded
            qkv = question_kv(e, x["raw"], na, lq_of(q), 4)
            first = x["first"]
            pred, toks = decode(e, arm_cache(art, qkv, ms), first, W.BATCH, True)
            lp = forced(e, arm_cache(art, qkv, ms), q["gold"], first, W.BATCH, True)
            res = dict(zip(QUANT, record(q, pred, toks, x["teacher"], lp)))
            # old flow (compressed article KV, question re-run): teacher-forced reference only
            olp = e.forced(SW.cache(art, ms), q["ids"], q["gold"], W.BATCH, True)
            okl, otop1 = per_position(old_teacher[qi], olp, q["gold"])
            for j, n in enumerate(QUANT):
                res[n].update(old_kl=okl[j], old_top1=otop1[j], old_first=int(olp[j, 0].argmax()),
                              cells=int(masks[n].sum()))
            res["exact"] = x["res"]
            first_tok = int(first.argmax(-1))
            qs.append(dict(res=res, first=first_tok, lq=lq_of(q), ngold=len(q["gold"]),
                           pad_same=pred[-1] == pred[-2],
                           scores_equal=bool(torch.equal(scores.float(), old["scores"])),
                           old_kl_diff={n: abs(float(torch.tensor(res[n]["old_kl"]).mean()) - old["res"][ARM_OF[n]]["kl"])
                                        for n in ARM_OF}))
        out["seed"][seed] = qs
        del art
    e.R = R[0]
    meta = dict(static=0, dynamic=L.meta_bytes(na, 2), local=L.meta_bytes(na, 64), u2=0, u4=0, exact=0)
    out.update(na=na, B=B, meta=meta)
    return out


# ------------------------------------------------------------------------------------------------ pilot
def plumbing(e, R, a):
    """checks 1-3 and 6 of PLAN.md section 8 on one article"""
    e.R = R[0]
    art = e.prefill_article(a["ids"])
    na, out = art["na"], dict(cache_max_diff=0.0, identity_pred_differ=0, identity_kl=0.0, joint_argmax_differ=0,
                              joint_max_dlogp=0.0)
    ones = torch.ones(1, E.NL, 2, E.NKV, na, dtype=torch.bool, device=e.dev)
    exact_art = dict(art)
    exact_art[4] = art["exact"]
    for q in a["questions"]:
        cache, raw, first = exact_question(e, art, q)
        qkv = question_kv(e, raw, na, len(q["ids"]), None)
        rebuilt = arm_cache(exact_art, qkv, ones)
        for x, y in zip(cache.layers, rebuilt.layers):
            for p, r in ((x.keys, y.keys), (x.values, y.values)):
                out["cache_max_diff"] = max(out["cache_max_diff"], float((p.float() - r.float()).abs().max()
                                                                         / p.float().abs().max()))
        p0, _ = decode(e, W.clone(cache), first, 1, False)
        p1, _ = decode(e, arm_cache(exact_art, qkv, ones), first, 1, False)
        out["identity_pred_differ"] += p0 != p1
        t = forced(e, W.clone(cache), q["gold"], first, 1, False)[0]
        lp = forced(e, arm_cache(exact_art, qkv, ones), q["gold"], first, 1, False)[0]
        out["identity_kl"] = max(out["identity_kl"], float((t.exp() * (t - lp)).sum(-1).max()))
        h = e._run(torch.tensor(a["ids"] + q["ids"], device=e.dev)[None], DynamicCache())
        j = torch.log_softmax(e.model.lm_head(h[:, -1]).float(), -1)
        s = torch.log_softmax(first.float(), -1)
        out["joint_argmax_differ"] += int(j.argmax(-1) != s.argmax(-1))
        top = s.topk(5).indices
        out["joint_max_dlogp"] = max(out["joint_max_dlogp"], float((j.gather(1, top) - s.gather(1, top)).abs().max()))
    out["causality"] = EW.causality(e, art, a["questions"][0], na, W.budget(a, EW.FRAC))
    return out


def saved_of(i):
    return torch.load(os.path.join(EA, "work", "test", f"{i}.pt"), weights_only=False)


def one(e, R, data, tabs, i):
    path = f"{OUT}/run/{i}"
    if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
        return None
    W.check_gpu()
    t0 = time.time()
    out = evaluate_article(e, R, data[i], i, tabs, saved_of(i))
    out["seconds"] = time.time() - t0
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.save(out, path + ".tmp")
    os.replace(path + ".tmp", path + ".pt")
    os.remove(path + ".lock")
    return out


def main():
    torch.set_grad_enabled(False)
    deadline = float(os.environ["DEADLINE"])
    data = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    tabs = torch.load(os.path.join(ROOT, "dynamic_refinement", "work", "tables.pt"), weights_only=False)
    dev = json.load(open(os.path.join(EA, "dev128.json")))
    e = E.Engine()
    R = SW.rotations(e)
    os.makedirs(os.path.join(OUT, "run"), exist_ok=True)
    if os.environ["MODE"] == "pilot":
        t0 = time.time()
        p = plumbing(e, R, data[dev[0]])
        p["plumbing_seconds"] = time.time() - t0
        secs, qs = [], []
        for i in dev[:PILOT]:
            out = one(e, R, data, tabs, i) or torch.load(f"{OUT}/run/{i}.pt", weights_only=False)
            secs.append(out["seconds"])
            qs += [q for s in SEEDS for q in out["seed"][s]]
            print(f"pilot article {i} {out['seconds']:.1f}s peak {out['peak_gib']:.1f}G", flush=True)
        p.update(seconds=secs, scores_differ=sum(not q["scores_equal"] for q in qs),
                 old_kl_max_diff=max(max(q["old_kl_diff"].values()) for q in qs),
                 first_token_differ=sum(any(r["toks"][:1] != q["res"]["exact"]["toks"][:1] for r in q["res"].values())
                                        for q in qs),
                 first_kl_max=max(abs(r["kl"][0]) for q in qs for r in q["res"].values()),
                 pad_differ=sum(not q["pad_same"] for q in qs))
        p["passed"] = bool(p["cache_max_diff"] < 1e-2 and p["identity_pred_differ"] == 0 and p["identity_kl"] < 1e-3
                           and p["joint_argmax_differ"] == 0 and p["joint_max_dlogp"] < .05 and p["scores_differ"] == 0
                           and p["old_kl_max_diff"] < 1e-5 and p["first_token_differ"] == 0 and p["first_kl_max"] < 1e-6
                           and p["pad_differ"] == 0 and all(all(c.values()) for c in p["causality"].values()))
        json.dump(p, open(os.path.join(HERE, "results", "probe.json"), "w"), indent=1)
        print(json.dumps(p, indent=1), flush=True)
        return
    path = os.path.join(OUT, "n.json")
    n = json.load(open(path))["n"]
    for k, i in enumerate(dev[:n]):
        if time.time() > deadline:
            return
        out = one(e, R, data, tabs, i)
        if out and k % 16 == 0:
            print(f"article {i} ({k}) {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
