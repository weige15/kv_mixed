"""One GPU, one shard of articles.  Usage: worker.py STAGE SHARD NSHARD   (started by launch.sh, which pins the GPU)
Stages: calib, greedy (single shard), calib_layer, test, sweep, reprefill.  Output work/<stage>/<article>.pt; finished
articles are skipped on restart.  Exit 75 = another process appeared on my GPU."""
import json
import os
import re
import string
import subprocess
import sys
import time
from collections import Counter

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, "work")
sys.path.insert(0, HERE)


def check_gpu():
    uuid = os.environ.get("MY_UUID")
    if not uuid:
        return
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    others = [l for l in out.splitlines() if l and l.split(",")[0].strip() == uuid and int(l.split(",")[1]) != os.getpid()]
    if others:
        print("another process on my GPU, leaving:", others, flush=True)
        sys.exit(75)


check_gpu()
if os.environ.get("MY_UUID"):  # claim the GPU now: loading weights from NFS takes minutes and an idle card looks free
    import torch as _t
    _t.zeros(1, device="cuda")
    time.sleep(5)
    check_gpu()
import engine as E  # noqa: E402
import masks as M  # noqa: E402
from transformers import DynamicCache  # noqa: E402

BATCH = 6
FRACS = (0.05, 0.10, 0.25, 0.40)


def budget(art, frac=0.15):
    lmax = max(len(q["ids"]) for q in art["questions"])
    return round(frac * (len(art["ids"]) + lmax)) - lmax


# ------------------------------------------------------------------------------------------------ SQuAD metrics
def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def em_f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    same = sum((Counter(p) & Counter(g)).values())
    f1 = 0.0 if not same else 2 * same / (len(p) + len(g))
    return float(p == g), f1 if p and g else float(p == g)


# ------------------------------------------------------------------------------------------------ evaluation of arms
def clone(c):
    d = DynamicCache()
    for l, layer in enumerate(c.layers):
        d.update(layer.keys, layer.values, l)
    return d


class Runner:
    def __init__(self):
        self.e = E.Engine()

    def teacher(self, art, q):
        return self.e.forced(self.e.cache(art, None), q["ids"], q["gold"], 1, False)[0]

    def evaluate(self, art, q, teacher, arms, generate=True, builder=None, batch=BATCH):
        """arms: name -> (32, Na) bool mask (or (Na,), same for all layers).  Returns name -> metrics; identical masks are
        run once."""
        na = art["na"]
        full = {n: (m if m.dim() == 2 else m[None].expand(32, na)) for n, m in arms.items()}
        uniq, key_of = {}, {}
        for n, m in full.items():
            key_of[n] = m.numpy().tobytes()
            uniq.setdefault(key_of[n], m)
        keys, res = list(uniq), {}
        gold = torch.tensor(q["gold"], device=self.e.dev)
        for i in range(0, len(keys), batch):
            ks = keys[i:i + batch]
            ms = torch.stack([uniq[k] for k in ks]).to(self.e.dev)
            # a cache is consumed by a pass: rebuild it (cheap) instead of holding a second copy during generation
            if builder:
                kept = builder(ms)
                mk = lambda: clone(kept)
            else:
                kept, mk = None, lambda: self.e.cache(art, ms)
            preds = self.e.generate(mk(), q["ids"], len(ks), True) if generate else [None] * len(ks)
            lp = self.e.forced(mk(), q["ids"], q["gold"], len(ks), True)
            del kept, mk
            kl = (teacher.exp() * (teacher - lp)).sum(-1).mean(-1)
            top1 = (lp.argmax(-1) == gold).float().mean(-1)
            d1 = (lp[:, 0] - teacher[0]).abs().max(-1).values  # is the first answer token really affected?
            for j, k in enumerate(ks):
                r = dict(kl=float(kl[j]), gold=float(top1[j]), d1=float(d1[j]))
                if generate:
                    r["pred"] = preds[j]
                    r["em"], r["f1"] = em_f1(preds[j], q["answer"])
                res[k] = r
        return {n: res[key_of[n]] for n in arms}

    def teacher_answer(self, art, q):
        p = self.e.generate(self.e.cache(art, None), q["ids"], 1, False)[0]
        em, f1 = em_f1(p, q["answer"])
        return dict(pred=p, em=em, f1=f1)


def uniform(na, v):
    return torch.full((na,), v, dtype=torch.bool)


def prev_rule(tail, att_q, B):
    """the previous run's attention rule: mass from the last 256 prompt positions, top tokens"""
    lq = att_q.shape[1]
    a = (att_q.sum((0, 1)) + tail[:, -(E.TAIL - lq):].sum((0, 1))).cpu()
    return M.take(a.argsort(descending=True, stable=True), B, len(a))


def donors(qi):
    """questions 0,1 share paragraph A; 2,3 share paragraph B"""
    return dict(same=[qi ^ 1], diff=[(qi // 2 ^ 1) * 2, (qi // 2 ^ 1) * 2 + 1])


def run_article(R, stage, a, cfg):
    art = R.e.prefill_article(a["ids"])
    na, B = art["na"], budget(a)
    qs = a["questions"]
    att = [R.e.attention(art, q["ids"]) for q in qs] if stage != "calib_layer" else None
    out = dict(na=na, B=B, n_docs=a["n_docs"], q=[])

    def F(qi, variant, b=B):
        return M.attention(att[qi], variant, b, qs[qi]["text"])

    for qi, q in enumerate(qs):
        t = R.teacher(art, q)
        span, ans = q["span"], q["ans_tok"]
        rec = dict(lq=len(q["ids"]), span=span, ans_tok=ans, answer=q["answer"])
        arms = {}
        if stage == "calib":
            arms = {"U4": uniform(na, True), "U2": uniform(na, False), "SR": M.sink_recent(B, na),
                    "E0": M.random_chunks(B, na, 1000 * qi)}
            for r in M.D_RULES:
                arms["D:" + r] = M.take(M.rule_order(r, B, na), B, na)
                arms["H:" + r] = M.gold(B, na, ans, span, r)
            for v in M.F_VARIANTS:
                arms["F:" + v] = F(qi, v)
            arms["Fprev"] = prev_rule(art["tail"], att[qi], B)
            rec["teacher"] = R.teacher_answer(art, q)
            rec["res"] = R.evaluate(art, q, t, arms)
            if a["index"] < 32:  # single-layer demotion from all-4, KL only
                lay = {}
                for l in range(32):
                    m = torch.ones(32, na, dtype=torch.bool)
                    m[l] = False
                    lay[f"L{l}"] = m
                rec["layer"] = R.evaluate(art, q, t, lay, generate=False)
        elif stage == "calib_layer":
            arms = {"I:" + n: M.layer_config(o, B, na) for n, o in cfg["I_candidates"].items()}
            rec["res"] = R.evaluate(art, q, t, arms)
        else:  # test, sweep, reprefill
            d, v, order = cfg["D"], cfg["F"], cfg["I_order"]

            def arms_at(b, seeds):
                out_ = {"SR": M.sink_recent(b, na), "D": M.take(M.rule_order(d, b, na), b, na), "F": F(qi, v, b),
                        "H": M.gold(b, na, ans, span, d), "I": M.layer_config(order, b, na)}
                for s in range(seeds):
                    out_[f"E{s}"] = M.random_chunks(b, na, 1000 * qi + s)
                return out_

            def mark(arms):
                m = {}
                for n, x in arms.items():
                    xx = x if x.dim() == 1 else x.float().mean(0)
                    cover = float(xx[torch.tensor(ans)].float().mean())
                    para = float(xx[span[0]:span[1]].float().mean())
                    m[n] = dict(ans=cover, para=para, frac=float(x.float().mean()))
                return m

            if stage == "test":
                arms = {"U4": uniform(na, True), "U2": uniform(na, False), "Fprev": prev_rule(art["tail"], att[qi], B),
                        **arms_at(B, 5)}
                for kind, idx in donors(qi).items():
                    for n, j in enumerate(idx):
                        arms[f"G_{kind}{n}"] = F(j, v)
                rec["teacher"] = R.teacher_answer(art, q)
                rec["res"] = R.evaluate(art, q, t, arms)
                rec["mask"] = mark(arms)
                rec["F_mask"] = arms["F"]
                rec["F_chunk"] = [float(arms["F"][lo:hi].float().mean()) for lo, hi in M.chunks(na)]
                jac = lambda x, y: float((x & y).sum() / (x | y).sum())
                rec["jaccard"] = {f"{k}{n}": jac(arms["F"], arms[f"G_{k}{n}"]) for k, idx in donors(qi).items() for n in range(len(idx))}
            elif stage == "sweep":
                for f in FRACS:
                    b = budget(a, f)
                    arms.update({f"{n}@{f}": m for n, m in arms_at(b, 1).items()})
                rec["res"] = R.evaluate(art, q, t, arms)
            elif stage == "reprefill":
                arms = {"U4": uniform(na, True), "U2": uniform(na, False), **arms_at(B, 1),
                        "G_diff0": F(donors(qi)["diff"][0], v)}
                rec["res"] = R.evaluate(art, q, t, arms, builder=lambda ms: R.e.cache_reprefill(a["ids"], ms), batch=4)
        out["q"].append(rec)
    return out


# ------------------------------------------------------------------------------------------------ greedy layer order
def greedy(R, arts, steps=5):
    """forward selection of whole layers at 4 bit (article), mean teacher-forced KL over the calibration questions"""
    chosen, trace = [], []
    teachers = {}
    for step in range(steps):
        total = {l: 0.0 for l in range(32) if l not in chosen}
        for i, a in enumerate(arts):
            check_gpu()
            art = R.e.prefill_article(a["ids"])
            na = art["na"]
            for qi, q in enumerate(a["questions"]):
                if (i, qi) not in teachers:
                    teachers[i, qi] = R.teacher(art, q)
                arms = {}
                for l in total:
                    m = torch.zeros(32, na, dtype=torch.bool)
                    m[chosen + [l]] = True
                    arms[l] = m
                for l, r in R.evaluate(art, q, teachers[i, qi], arms, generate=False).items():
                    total[l] += r["kl"]
        best = min(total, key=total.get)
        chosen.append(best)
        trace.append(dict(layer=best, kl=total[best] / (4 * len(arts))))
        print(f"greedy step {step + 1}: layer {best}, KL {trace[-1]['kl']:.4f}", flush=True)
    return chosen, trace


def main():
    stage, shard, nshard = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.set_grad_enabled(False)
    src = "calib" if stage in ("calib", "greedy", "calib_layer") else "test"
    arts = torch.load(os.path.join(WORK, src + ".pt"), weights_only=False)
    for i, a in enumerate(arts):
        a["index"] = i
    if stage == "sweep":
        arts = arts[:128]
    limit = int(os.environ.get("LIMIT", 0))
    cfg_path = os.path.join(WORK, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else None
    R = Runner()
    if src == "test":  # weights may be loaded early; no test article is touched before the configuration is frozen
        while not (os.path.exists(cfg_path) and '"S"' in open(cfg_path).read()):
            time.sleep(10)
        time.sleep(5)
        cfg = json.load(open(cfg_path))
    if stage == "greedy":
        order, trace = greedy(R, arts[:32])
        json.dump(dict(order=order, trace=trace), open(os.path.join(WORK, "greedy.json"), "w"))
        return
    out_dir = os.path.join(WORK, stage)
    os.makedirs(out_dir, exist_ok=True)
    done = 0
    for a in arts[shard::nshard]:
        path = f"{out_dir}/{a['index']}"
        if os.path.exists(path + ".pt") or not claim(path + ".lock"):
            continue
        check_gpu()
        t0 = time.time()
        out = run_article(R, stage, a, cfg)
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path + ".pt")
        os.remove(path + ".lock")
        done += 1
        if done <= 3 or done % 10 == 0:
            line = " ".join(f"{k} {r.get('em', float('nan')):.0f}/{r['kl']:.3f}" for k, r in out["q"][0]["res"].items() if ":" not in k)
            print(f"{done} article {a['index']} {time.time() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G | {line}", flush=True)
        if limit and done >= limit:
            break


def claim(lock):
    """one article, one worker: exclusive lock file holding the pid; a lock of a dead process is taken over"""
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                os.kill(int(open(lock).read()), 0)
                return False
            except (ProcessLookupError, ValueError, FileNotFoundError):
                if os.path.exists(lock):
                    os.remove(lock)
    return False


if __name__ == "__main__":
    main()
