"""Exploratory budget study (PLAN.md).  Usage: xworker.py xcalib|xtest   (started by xlaunch.py, which pins the GPU).
Imports the frozen code in ../src unchanged.  Output explore_budget/work/<stage>/<article>.pt, resumable."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.dont_write_bytecode = True

import torch  # noqa: E402

import worker as W  # noqa: E402  (claims the GPU before loading anything)
import masks as M  # noqa: E402

FRACS = (0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
SEED2 = 777  # second quantisation-noise realisation: same quantiser, other rotation signs


def second_rotation(e):
    g = torch.Generator().manual_seed(SEED2)
    return {k: (torch.randint(0, 2, (R.shape[0],), generator=g) * 2 - 1).float().to(R.device)[:, None] * R
            for k, R in e.R.items()}


def chunk_share(m, na):
    x = m.float() if m.dim() == 1 else m.float().mean(0)
    return torch.tensor([float(x[a:b].mean()) for a, b in M.chunks(na)], dtype=torch.float16)


class Runner(W.Runner):
    """W.Runner.evaluate with every batch padded to W.BATCH: the same mask gives different numbers at batch sizes < 6
    (floating point, amplified by the quantiser's rounding), and identical numbers at size 6 whatever else is in it."""

    def evaluate(self, art, q, teacher, arms):
        na = art["na"]
        full = {n: (m if m.dim() == 2 else m[None].expand(32, na)) for n, m in arms.items()}
        uniq, key_of = {}, {}
        for n, m in full.items():
            key_of[n] = m.numpy().tobytes()
            uniq.setdefault(key_of[n], m)
        keys, res = list(uniq), {}
        gold = torch.tensor(q["gold"], device=self.e.dev)
        for i in range(0, len(keys), W.BATCH):
            ks = keys[i:i + W.BATCH]
            pad = ks + [ks[-1]] * (W.BATCH - len(ks))
            ms = torch.stack([uniq[k] for k in pad]).to(self.e.dev)
            preds = self.e.generate(self.e.cache(art, ms), q["ids"], W.BATCH, True)
            lp = self.e.forced(self.e.cache(art, ms), q["ids"], q["gold"], W.BATCH, True)
            kl = (teacher.exp() * (teacher - lp)).sum(-1).mean(-1)
            top1 = (lp.argmax(-1) == gold).float().mean(-1)
            for j, k in enumerate(ks):
                em, f1 = W.em_f1(preds[j], q["answer"])
                res[k] = dict(kl=float(kl[j]), gold=float(top1[j]), pred=preds[j], em=em, f1=f1)
        return {n: res[key_of[n]] for n in arms}


def run_article(R, stage, a, cfg, sel, R2):
    art = R.e.prefill_article(a["ids"])
    na = art["na"]
    qs = a["questions"]
    att = [R.e.attention(art, q["ids"]) for q in qs]
    teachers = [R.teacher(art, q) for q in qs]
    out = dict(na=na, B={f: W.budget(a, f) for f in FRACS}, q=[])
    for qi, q in enumerate(qs):
        lo, hi = q["text"]
        av = att[qi].sum(0)[lo:hi].sum(0).cpu()  # question words, all layers: the locked attention query
        out["q"].append(dict(lq=len(q["ids"]), att=(av / av.sum()).half()))

    def F(qi, variant, b):
        return M.attention(att[qi], variant, b, qs[qi]["text"])

    def P(rule, b):
        return M.take(M.rule_order(rule, b, na), b, na)

    for qi, q in enumerate(qs):
        arms = {}
        for f in FRACS:
            b = out["B"][f]
            if stage == "xcalib":
                for v in M.F_VARIANTS:
                    arms[f"F:{v}@{f}"] = F(qi, v, b)
                for r in M.D_RULES:
                    arms[f"P:{r}@{f}"] = P(r, b)
                for n, o in cfg["I_candidates"].items():
                    arms[f"I:{n}@{f}"] = M.layer_config(o, b, na)
                arms[f"SR@{f}"] = M.sink_recent(b, na)
                arms[f"E0@{f}"] = M.random_chunks(b, na, 1000 * qi)
            else:
                s = sel["budgets"][str(f)]
                arms.update({f"F@{f}": F(qi, cfg["F"], b), f"SR@{f}": M.sink_recent(b, na), f"D@{f}": P(cfg["D"], b),
                             f"I@{f}": M.layer_config(cfg["I_order"], b, na), f"E0@{f}": M.random_chunks(b, na, 1000 * qi),
                             f"Fsel@{f}": F(qi, s["F"], b), f"Psel@{f}": P(s["P"], b),
                             f"Isel@{f}": M.layer_config(cfg["I_candidates"][s["I"]], b, na)})
        if stage == "xtest":  # descriptive check of Gate C: the swapped masks, in full batches
            for n, j in enumerate(W.donors(qi)["diff"]):
                arms[f"Gchk{n}@0.15"] = F(j, cfg["F"], out["B"][0.15])
        rec = out["q"][qi]
        rec["res"] = R.evaluate(art, q, teachers[qi], arms)
        rec["share"] = {n: chunk_share(m, na) for n, m in arms.items() if n.startswith(("F", "E0"))}

    if stage == "xtest":  # second noise realisation: the article has to be quantised again
        first, R.e.R = R.e.R, R2
        art2 = R.e.prefill_article(a["ids"])
        for qi, q in enumerate(qs):
            arms = {"U4": W.uniform(na, True), "U2": W.uniform(na, False)}
            for f in FRACS:
                b = out["B"][f]
                arms.update({f"F@{f}": F(qi, cfg["F"], b), f"SR@{f}": M.sink_recent(b, na),
                             f"I@{f}": M.layer_config(cfg["I_order"], b, na), f"E0@{f}": M.random_chunks(b, na, 1000 * qi)})
            out["q"][qi]["res2"] = R.evaluate(art2, q, teachers[qi], arms)
        R.e.R = first
    return out


def main():
    stage = sys.argv[1]
    torch.set_grad_enabled(False)
    arts = torch.load(os.path.join(ROOT, "work", "calib.pt" if stage == "xcalib" else "test.pt"), weights_only=False)
    cfg = json.load(open(os.path.join(ROOT, "work", "config.json")))
    sel = json.load(open(os.path.join(HERE, "selection.json"))) if stage == "xtest" else None
    R = Runner()
    R2 = second_rotation(R.e)
    out_dir = os.path.join(OUT, stage)
    os.makedirs(out_dir, exist_ok=True)
    limit, done = int(os.environ.get("LIMIT", 0)), 0
    for i, a in enumerate(arts):
        path = f"{out_dir}/{i}"
        if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
            continue
        W.check_gpu()
        t0 = time.time()
        out = run_article(R, stage, a, cfg, sel, R2)
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path + ".pt")
        os.remove(path + ".lock")
        done += 1
        if done <= 3 or done % 10 == 0:
            print(f"{done} article {i} {time.time() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G", flush=True)
        if limit and done >= limit:
            break


if __name__ == "__main__":
    main()
