"""One GPU (started by claunch.py).  MODE=check: the pre-run checks of PLAN.md section 7 on OLD data -> work/check.json.
MODE=run: sensitivity of the 64 old calibration articles under the three new seeds -> wait for tables.pt -> the 247
confirmation articles.  One article per file, lock files, resumable.  Methods and sensitivity are imported unchanged."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [HERE, os.path.join(ROOT, "dynamic_refinement")]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import drworker as DR  # noqa: E402  (-> ssworker -> worker, which claims the GPU before loading anything)
import engine as E  # noqa: E402  (src/, put on sys.path by drworker)
import sslib as S  # noqa: E402
import drlib as D  # noqa: E402
import worker as W  # noqa: E402

SW = DR.SW
SEEDS = (13007, 27183, 59359)
OLD = (4242, 777)
FRAC = 0.05
ARMS = dict(A="A", B="Dyn", C="C", D="D")  # our name -> name in drworker.build; U = uniform 4 bit


def rotation(e, base, seed):
    """the construction of the old second seed (ssworker.rotations): seeded signs times the base (4242) rotation"""
    if seed == 4242:
        return base
    g = torch.Generator().manual_seed(seed)
    return {k: (torch.randint(0, 2, (R.shape[0],), generator=g) * 2 - 1).float().to(R.device)[:, None] * R
            for k, R in base.items()}


def now():
    torch.cuda.synchronize()
    return time.time()


def evaluate_article(e, R, a, seeds, tabs):
    """every seed, every question: the five arms in one batch of 6 (the last one repeated)"""
    out = dict(seed={})
    teachers, avs, att_s = None, None, []
    for si, seed in enumerate(seeds):
        e.R = R[seed]
        art = e.prefill_article(a["ids"])
        na, B = art["na"], W.budget(a, FRAC)
        if teachers is None:  # exact cache: independent of the rotation
            teachers = [e.forced(e.cache(art, None), q["ids"], q["gold"], 1, False)[0] for q in a["questions"]]
            avs = []
            for q in a["questions"]:
                t0 = now()
                avs.append(e.attention(art, q["ids"]).sum(0)[q["text"][0]:q["text"][1]].sum(0).cpu())
                att_s.append(now() - t0)
        qs = []
        for qi, q in enumerate(a["questions"]):
            arms, secs = {}, {}
            for n, old in ARMS.items():
                t0 = time.time()
                arms[n] = DR.build(old, a, q, na, avs[qi], None, tabs, si, "all", None)
                secs[n] = time.time() - t0
                assert int(arms[n].sum()) == B * 512, (n, int(arms[n].sum()), B * 512)
            arms["U"] = torch.ones(32, 2, 8, na, dtype=torch.bool)
            res = SW.evaluate(e, art, q, teachers[qi], arms, True)
            for n, m in arms.items():
                total = int(m.sum())
                res[n].update(cells=total, pos0=int(m[..., 0].sum()), k=float(m[:, 0].sum()) / total,
                              cover=float(m[..., q["ans_tok"]].float().mean()))
            qs.append(dict(res=res, select_seconds=secs))
        out["seed"][seed] = qs
        del art
    e.R = R[4242]
    out.update(na=na, B=B, lmax=max(len(q["ids"]) for q in a["questions"]), att_seconds=att_s)
    return out


def sensitivity(e, R, a, index, seeds):
    """ssworker.sensitivity fills two seed slots per call: call it for seeds two at a time"""
    parts, got = [], None
    for i in range(0, len(seeds), 2):
        chunk = [R[s] for s in seeds[i:i + 2]]
        e.R = chunk[0]
        got = SW.sensitivity(e, chunk, a, index)
        parts.append({k: got[k][:len(chunk)] for k in ("fisher", "recon")})
    e.R = R[4242]
    return dict(got, **{k: torch.cat([p[k] for p in parts]) for k in ("fisher", "recon")})


def check(e, R, base):
    load = lambda *p: torch.load(os.path.join(ROOT, *p), weights_only=False)
    out = {}
    # rotations
    second = SW.rotations(e)[1]
    out["rotation_777_matches_old_code"] = all(torch.equal(second[k], R[777][k]) for k in base)
    sig = lambda s: torch.cat([(R[s][k] * base[k]).sum(1) for k in base]) > 0
    names = (*OLD, *SEEDS)
    out["rotation_sign_difference"] = {f"{a}-{b}": float((sig(a) != sig(b)).float().mean())
                                       for i, a in enumerate(names) for b in names[i + 1:]}
    # sensitivity: the per-seed calls must give the saved tables of the old seeds
    calib = load("work", "calib.pt")
    worst, same = 0.0, []
    for i in range(2):
        old = load("strong_static", "work", "sens", f"{i}.pt")
        e.R = base
        both = sensitivity(e, R, calib[i], i, OLD)
        alone = sensitivity(e, R, calib[i], i, (777,))
        for x, y in ((both["fisher"][0], old["fisher"][0]), (both["fisher"][1], old["fisher"][1]),
                     (alone["fisher"][0], old["fisher"][1])):
            worst = max(worst, float((x - y).abs().max() / y.abs().max()))
        na, B = both["na"], W.budget(calib[i], FRAC)
        for si in range(2):
            m, n = (S.mask("headkv:fisher", na, B, S.tables([r], si)) for r in (both, old))
            same.append(float((m & n).sum() / m.sum()))
    out["sensitivity_max_rel_diff"], out["sensitivity_mask_overlap_min"] = worst, min(same)
    # old test articles, old seeds: the new batch must give the saved predictions and KL
    tabs = load("strong_static", "work", "tables.pt")
    data = load("work", "test.pt")
    diff = {n: dict(n=0, pred_differ=0, max_abs_kl_diff=0.0) for n in ("A", "B", "C", "D", "U_4242", "U_777")}
    t0 = now()
    for i in range(8):
        W.check_gpu()
        got = evaluate_article(e, R, data[i], OLD, tabs)
        dr = load("dynamic_refinement", "work", "test", f"{i}.pt")
        main = load("work", "test", f"{i}.pt")
        xt = load("explore_budget", "work", "xtest", f"{i}.pt")
        for seed in OLD:
            for qi in range(4):
                res = got["seed"][seed][qi]["res"]
                old = {n: dr["seed"][seed][qi]["res"][o] for n, o in ARMS.items()}
                key = "U_4242" if seed == 4242 else "U_777"
                old[key] = main["q"][qi]["res"]["U4"] if seed == 4242 else xt["q"][qi]["res2"]["U4"]
                for n, o in old.items():
                    x = res["U" if n.startswith("U") else n]
                    d = diff[n]
                    d["n"] += 1
                    d["pred_differ"] += x["pred"] != o["pred"]
                    d["max_abs_kl_diff"] = max(d["max_abs_kl_diff"], abs(x["kl"] - o["kl"]))
    out["seconds_per_old_article_2_seeds"] = (now() - t0) / 8
    out["reproduction"] = diff
    # padding: D alone (six copies) against D inside the mixed batch
    a = data[0]
    e.R = base
    art = e.prefill_article(a["ids"])
    q = a["questions"][0]
    t = e.forced(e.cache(art, None), q["ids"], q["gold"], 1, False)[0]
    av = e.attention(art, q["ids"]).sum(0)[q["text"][0]:q["text"][1]].sum(0).cpu()
    mask = DR.build("D", a, q, art["na"], av, None, tabs, 0, "all", None)
    alone = SW.evaluate(e, art, q, t, {"D": mask}, True)["D"]
    inside = load("dynamic_refinement", "work", "test", "0.pt")["seed"][4242][0]["res"]["D"]
    out["padding"] = dict(same_pred=alone["pred"] == inside["pred"], abs_kl_diff=abs(alone["kl"] - inside["kl"]))
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    json.dump(out, open(os.path.join(OUT, "check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def stage(e, R, name, arts, fn, deadline):
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    for i, a in enumerate(arts):
        path = f"{out_dir}/{i}"
        if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
            continue
        if time.time() > deadline:
            os.remove(path + ".lock")
            sys.exit(0)
        W.check_gpu()
        t0 = time.time()
        out = fn(i, a)
        out["seconds"] = time.time() - t0
        out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path + ".pt")
        os.remove(path + ".lock")
        if i < 3 or i % 16 == 0:
            print(f"{name} article {i} {out['seconds']:.1f}s peak {out['peak_gib']:.1f}G", flush=True)


def main():
    torch.set_grad_enabled(False)
    deadline = float(os.environ["DEADLINE"])
    e = E.Engine()
    base = e.R
    R = {s: rotation(e, base, s) for s in (*OLD, *SEEDS)}
    if os.environ["MODE"] == "check":
        return check(e, R, base)
    calib = torch.load(os.path.join(ROOT, "work", "calib.pt"), weights_only=False)[:64]
    stage(e, R, "sens", calib, lambda i, a: sensitivity(e, R, a, i, SEEDS), deadline)
    path = os.path.join(OUT, "tables.pt")
    while not os.path.exists(path):
        if time.time() > deadline:
            return
        time.sleep(5)
    tabs = torch.load(path, weights_only=False)
    arts = torch.load(os.path.join(OUT, "confirm.pt"), weights_only=False)
    stage(e, R, "test", arts, lambda i, a: evaluate_article(e, R, a, SEEDS, tabs), deadline)


if __name__ == "__main__":
    main()
