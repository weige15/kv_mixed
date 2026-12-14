"""One long-lived worker per GPU (started by sslaunch.py).  Works through the stages sens -> screen -> gen -> test, one
article at a time (lock files, resumable); waits for the coordinator to write the tables / selections between stages.
Imports ../src unchanged."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import worker as W  # noqa: E402  (claims the GPU before loading anything)
import engine as E  # noqa: E402
import masks as M  # noqa: E402
import sslib as S  # noqa: E402
from transformers import DynamicCache  # noqa: E402

SEEDS = (4242, 777)
FRAC = 0.05
N = dict(sens=64, screen=64, gen=64, test=512)
NSAMPLE = 2


def rotations(e):
    g = torch.Generator().manual_seed(SEEDS[1])
    second = {k: (torch.randint(0, 2, (R.shape[0],), generator=g) * 2 - 1).float().to(R.device)[:, None] * R
              for k, R in e.R.items()}
    return (e.R, second)


def cache(art, ms):
    """ms (B, 32, 2, 8, Na)"""
    c = DynamicCache()
    for l in range(E.NL):
        k = torch.where(ms[:, l, 0, :, :, None], art[4][l][0], art[2][l][0])
        v = torch.where(ms[:, l, 1, :, :, None], art[4][l][1], art[2][l][1])
        c.update(k, v, l)
    return c


def evaluate(e, art, q, teacher, arms, generate):
    """arms: name -> mask.  Batches of exactly 6 (the last one padded), as in explore_budget."""
    names, res = list(arms), {}
    gold = torch.tensor(q["gold"], device=e.dev)
    for i in range(0, len(names), W.BATCH):
        ks = names[i:i + W.BATCH]
        pad = ks + [ks[-1]] * (W.BATCH - len(ks))
        ms = torch.stack([arms[k] for k in pad]).to(e.dev)
        preds = e.generate(cache(art, ms), q["ids"], W.BATCH, True) if generate else None
        lp = e.forced(cache(art, ms), q["ids"], q["gold"], W.BATCH, True)
        kl = (teacher.exp() * (teacher - lp)).sum(-1).mean(-1)
        top1 = (lp.argmax(-1) == gold).float().mean(-1)
        for j, k in enumerate(ks):
            r = dict(kl=float(kl[j]), gold=float(top1[j]))
            if generate:
                r["pred"] = preds[j]
                r["em"], r["f1"] = W.em_f1(preds[j], q["answer"])
            res[k] = r
    return res


def sensitivity(e, R, a, index):
    """first-order benefit of each (slot, token) cell: (g.d2)^2 - (g.d4)^2, g = gradient of the log-probability of a token
    sampled from the exact-KV model, at the exact cache"""
    arts = []
    for rot in R:
        e.R = rot
        arts.append(e.prefill_article(a["ids"]))
    e.R = R[0]
    na = arts[0]["na"]
    buckets = S.bucket_positions(na)
    B = torch.zeros(na, S.NB, device=e.dev)
    for i, p in enumerate(buckets):
        B[torch.from_numpy(p.copy()).to(e.dev), i] = 1
    fisher = torch.zeros(2, S.NSLOT, na, device=e.dev)
    recon = torch.zeros(2, S.NSLOT, na, device=e.dev)
    att = torch.zeros(na, device=e.dev)
    for s, art in enumerate(arts):
        for l in range(E.NL):
            for kv in range(2):
                x = art["exact"][l][kv].float()
                d = [(art[b][l][kv].float() - x).square().sum(-1)[0] for b in (2, 4)]
                recon[s, (2 * l + kv) * 8:(2 * l + kv + 1) * 8] = d[0] - d[1]
    gen = torch.Generator(e.dev).manual_seed(index)
    for q in a["questions"]:
        av = e.attention(arts[0], q["ids"]).sum(0)[q["text"][0]:q["text"][1]].sum(0)  # as the locked attention variant
        att += av / av.sum()
        ids = torch.tensor(q["ids"] + q["gold"][:-1], device=e.dev)[None]
        leaves = [[arts[0]["exact"][l][kv].detach().requires_grad_(True) for kv in (0, 1)] for l in range(E.NL)]
        with torch.enable_grad():
            c = DynamicCache()
            for l in range(E.NL):
                c.update(leaves[l][0], leaves[l][1], l)
            h = e.model.model(ids, past_key_values=c, use_cache=True).last_hidden_state[:, len(q["ids"]) - 1:]
            lp = torch.log_softmax(e.model.lm_head(h).float(), -1)[0]
            flat = [x for pair in leaves for x in pair]
            for j in range(NSAMPLE):
                y = torch.multinomial(lp.detach().exp(), 1, generator=gen)
                grads = torch.autograd.grad(lp.gather(1, y).sum(), flat, retain_graph=j + 1 < NSAMPLE)
                for s, art in enumerate(arts):
                    for i, g in enumerate(grads):
                        l, kv = divmod(i, 2)
                        x = art["exact"][l][kv].float()
                        g = g.float()
                        d2, d4 = ((g * (art[b][l][kv].float() - x)).sum(-1)[0].square() for b in (2, 4))
                        fisher[s, i * 8:(i + 1) * 8] += d2 - d4
        del c, h, lp, grads, leaves, flat
    n = len(a["questions"])
    return dict(na=na, fisher=(fisher @ B).double().cpu() / (n * NSAMPLE), recon=(recon @ B).double().cpu(),
                att=(att @ B).double().cpu() / n, count=B.sum(0).double().cpu())


def arm_mask(e, art, att, q, a, name, frac, tabs, seed_index, fold):
    na = art["na"]
    b = W.budget(a, frac)
    wide = lambda m: (m if m.dim() == 2 else m[None].expand(32, na))[:, None, None].expand(32, 2, 8, na)
    if name == "U4":
        return torch.ones(32, 2, 8, na, dtype=torch.bool)
    if name == "U2":
        return torch.zeros(32, 2, 8, na, dtype=torch.bool)
    if name == "SR":
        return wide(M.sink_recent(b, na))
    if name == "LW":
        return wide(M.layer_config(CFG["I_order"], b, na))
    if name == "F":
        return wide(M.attention(att, CFG["F"], b, q["text"]))
    return S.mask(name, na, b, tabs[fold][seed_index])


def evaluate_article(e, R, stage, a, index, tabs, sel):
    out = dict(seed={})
    teachers, atts = None, None
    for si, seed in enumerate(SEEDS):
        e.R = R[si]
        art = e.prefill_article(a["ids"])
        if teachers is None:
            teachers = [e.forced(e.cache(art, None), q["ids"], q["gold"], 1, False)[0] for q in a["questions"]]
            atts = [e.attention(art, q["ids"]) for q in a["questions"]]
        qs = []
        for qi, q in enumerate(a["questions"]):
            if stage == "test":
                arms = {f"{n}@{f}": arm_mask(e, art, atts[qi], q, a, n, f, tabs, si, "all") for n, f in sel["test"]}
            else:
                names = sel["gen"] if stage == "gen" else S.STATIC + ["SR", "LW", "F", "U4", "U2"]
                arms = {n: arm_mask(e, art, atts[qi], q, a, n, FRAC, tabs, si, f"fold{index % 2}") for n in names}
            qs.append(evaluate(e, art, q, teachers[qi], arms, stage != "screen"))
        out["seed"][seed] = qs
        del art
    e.R = R[0]
    return out


def main():
    global CFG
    torch.set_grad_enabled(False)
    CFG = json.load(open(os.path.join(ROOT, "work", "config.json")))
    deadline = float(os.environ["DEADLINE"])
    data = {n: torch.load(os.path.join(ROOT, "work", n + ".pt"), weights_only=False) for n in ("calib", "test")}
    e = E.Engine()
    R = rotations(e)
    wait_for = dict(sens=None, screen="tables.pt", gen="shortlist.json", test="selection.json")
    for stage in ("sens", "screen", "gen", "test"):
        dep = wait_for[stage] and os.path.join(OUT, wait_for[stage])
        while dep and not os.path.exists(dep):
            if time.time() > deadline:
                return
            time.sleep(5)
        tabs = torch.load(os.path.join(OUT, "tables.pt"), weights_only=False) if stage != "sens" else None
        sel = None
        if stage in ("gen", "test"):
            sel = json.load(open(os.path.join(OUT, wait_for[stage])))
        out_dir = os.path.join(OUT, stage)
        os.makedirs(out_dir, exist_ok=True)
        arts = data["test" if stage == "test" else "calib"][:N[stage]]
        for i, a in enumerate(arts):
            path = f"{out_dir}/{i}"
            if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
                continue
            if time.time() > deadline:
                os.remove(path + ".lock")
                return
            W.check_gpu()
            t0 = time.time()
            out = sensitivity(e, R, a, i) if stage == "sens" else evaluate_article(e, R, stage, a, i, tabs, sel)
            out["seconds"] = time.time() - t0
            torch.save(out, path + ".tmp")
            os.replace(path + ".tmp", path + ".pt")
            os.remove(path + ".lock")
            if i < 3 or i % 8 == 0:
                print(f"{stage} article {i} {out['seconds']:.1f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G", flush=True)


if __name__ == "__main__":
    main()
