"""One long-lived worker per GPU (started by drlaunch.py).  Stages sens (extra calibration articles) -> calib -> test,
one article at a time (lock files, resumable).  Imports ../src and ../strong_static unchanged."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "strong_static")]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import ssworker as SW  # noqa: E402  (imports worker, which claims the GPU before loading anything)
import worker as W  # noqa: E402
import engine as E  # noqa: E402
import masks as M  # noqa: E402
import sslib as S  # noqa: E402
import drlib as D  # noqa: E402

SEEDS = SW.SEEDS
FRAC = 0.05
N = dict(sens=64, calib=64, test=512)
NCHECK = 8
CALIB_ARMS = ["joint:full", "A", "B", "Dyn", "C", "D", "E-raw", "E-norm", "E-chunk", "F", "SR"]


def now():
    torch.cuda.synchronize()
    return time.time()


def question_info(e, art, q, times):
    t0 = now()
    av = e.attention(art, q["ids"]).sum(0)[q["text"][0]:q["text"][1]].sum(0).cpu()
    t1 = now()
    att_h = D.head_attention(e, art, q["ids"], q["text"]).cpu()
    t2 = now()
    times["att"] = t1 - t0
    times["head_att"] = t2 - t1
    return av, att_h


def build(name, a, q, na, av, att_h, tabs, si, fold, variant):
    B = W.budget(a, FRAC)
    T = tabs[fold][si]
    if name == "joint:full":
        return S.mask("joint:full", na, B, T)
    if name == "A":
        return S.mask("headkv:fisher", na, B, T)
    if name == "B":
        return S.mask("joint:full", na, B, tabs[fold + "+"][si])
    if name in ("Dyn", "SR"):
        m = M.attention(av.expand(1, 1, na).expand(2, 1, na), "block-all-chunk", B, None) if name == "Dyn" else M.sink_recent(B, na)
        return m.expand(32, 2, 8, na)
    order = D.chunk_order(av, na)
    if name == "C":
        return D.kv_split(order, B, na, 2 * B)
    if name == "D":
        return D.kv_split(order, B, na, round(1.5 * B))
    if name == "F":
        return D.hybrid(T["fisher"], order, B, na)
    v = name[2:] if name.startswith("E-") else variant
    return D.times_sensitivity(att_h, av, T["slot"], v, B)


def evaluate_article(e, R, stage, a, index, tabs, variant):
    out = dict(seed={})
    teachers, info = None, None
    fold = f"fold{index % 2}" if stage == "calib" else "all"
    for si, seed in enumerate(SEEDS):
        e.R = R[si]
        art = e.prefill_article(a["ids"])
        na, B = art["na"], W.budget(a, FRAC)
        if teachers is None:
            teachers = [e.forced(e.cache(art, None), q["ids"], q["gold"], 1, False)[0] for q in a["questions"]]
            info = []
            for q in a["questions"]:
                times = {}
                info.append((*question_info(e, art, q, times), times))
                # Dynamic mask exactly as the locked code builds it, from the unmodified attention
                assert torch.allclose(info[-1][1].sum((0, 1)), info[-1][0], rtol=2e-2, atol=1e-3), "head attention != attention"
        qs = []
        for qi, q in enumerate(a["questions"]):
            av, att_h, times = info[qi]
            names = CALIB_ARMS if stage == "calib" else ["A", "E", "D", "C", "F", "B"]
            arms, secs = {}, {}
            for n in names:
                t0 = time.time()
                arms[n] = build(n, a, q, na, av, att_h, tabs, si, fold, variant)
                secs[n] = time.time() - t0
            res = SW.evaluate(e, art, q, teachers[qi], arms, True)
            refs = {n: arms[n] if n in arms else build(n, a, q, na, av, att_h, tabs, si, fold, variant)
                    for n in ("joint:full", "Dyn", "SR")}
            if stage == "test" and index < NCHECK:
                res.update(SW.evaluate(e, art, q, teachers[qi], refs, True))
            for n, m in {**refs, **arms}.items():
                assert int(m.sum()) == B * 512, (n, int(m.sum()), B * 512)
                res.setdefault(n, {}).update(stats=D.stats(m, q["ans_tok"], refs["joint:full"], refs["Dyn"]))
            qs.append(dict(res=res, select_seconds=secs, **times))
        out["seed"][seed] = qs
        del art
    e.R = R[0]
    return out


def load_tables(stage):
    path = os.path.join(OUT, "tables.pt")
    while not os.path.exists(path):
        if time.time() > float(os.environ["DEADLINE"]):
            sys.exit(0)
        time.sleep(5)
    return torch.load(path, weights_only=False)


def main():
    torch.set_grad_enabled(False)
    deadline = float(os.environ["DEADLINE"])
    data = {n: torch.load(os.path.join(ROOT, "work", n + ".pt"), weights_only=False) for n in ("calib", "test")}
    data["sens"] = torch.load(os.path.join(OUT, "calib_extra.pt"), weights_only=False)
    e = E.Engine()
    R = SW.rotations(e)
    stages = ["probe"] if os.environ.get("PROBE") else ["sens", "calib", "test"]
    for stage in stages:
        if stage == "probe":
            probe(e, R, data)
            return
        tabs = load_tables(stage) if stage != "sens" else None
        variant = None
        if stage == "test":
            path = os.path.join(OUT, "selection.json")
            while not os.path.exists(path):
                if time.time() > deadline:
                    return
                time.sleep(5)
            variant = json.load(open(path))["E_variant"]
        out_dir = os.path.join(OUT, stage)
        os.makedirs(out_dir, exist_ok=True)
        arts = data[stage][:N[stage]]
        for i, a in enumerate(arts):
            path = f"{out_dir}/{i}"
            if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
                continue
            if time.time() > deadline:
                os.remove(path + ".lock")
                return
            W.check_gpu()
            t0 = time.time()
            # extra calibration articles get their own label-sampling seeds (64..127)
            out = SW.sensitivity(e, R, a, i + 64) if stage == "sens" else evaluate_article(e, R, stage, a, i, tabs, variant)
            out["seconds"] = time.time() - t0
            out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
            torch.save(out, path + ".tmp")
            os.replace(path + ".tmp", path + ".pt")
            os.remove(path + ".lock")
            if i < 3 or i % 16 == 0:
                print(f"{stage} article {i} {out['seconds']:.1f}s peak {out['peak_gib']:.1f}G", flush=True)


def probe(e, R, data):
    """2 calibration articles through every code path, with stand-in tables from the 64 old articles"""
    rows = [torch.load(os.path.join(ROOT, "strong_static", "work", "sens", f"{i}.pt"), weights_only=False) for i in range(64)]
    import drlaunch as L
    tabs = L.make_tables(rows, [])
    t0 = now()
    SW.sensitivity(e, R, data["sens"][0], 64)
    print(f"probe sens {now() - t0:.1f}s", flush=True)
    for stage, i in (("calib", 0), ("test", 0), ("test", 20)):
        t0 = now()
        W.check_gpu()
        out = evaluate_article(e, R, stage, data["calib"][i], i, tabs, "raw")
        q = out["seed"][SEEDS[0]][0]
        print(f"probe {stage} article {i}: {now() - t0:.1f}s att {q['att']:.3f}s head_att {q['head_att']:.3f}s select",
              {n: round(s, 3) for n, s in q["select_seconds"].items()},
              "peak %.1fG" % (torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
        for n, r in q["res"].items():
            s = r["stats"]
            print(f"   {n:11s} em {r.get('em')} kl {r.get('kl', float('nan')):.4f} cells {s['cells']} pos0 {s['pos0']} cover {s['cover']:.2f} k {s['k']:.3f}"
                  f" ov_static {s['ov_static']:.3f} ov_dyn {s['ov_dyn']:.3f}", flush=True)
    # the reference arms must give exactly the saved numbers (calibration seed 4242 of strong_static/work/gen)
    old = torch.load(os.path.join(ROOT, "strong_static", "work", "gen", "0.pt"), weights_only=False)
    tabs_old = torch.load(os.path.join(ROOT, "strong_static", "work", "tables.pt"), weights_only=False)
    tabs_new = L.make_tables(rows, [])
    for k in ("fold0", "all"):
        assert all((tabs_old[k][s]["fisher"] == tabs_new[k][s]["fisher"]).all() for s in (0, 1)), "tables differ"
    new = evaluate_article(e, R, "calib", data["calib"][0], 0, tabs_new, "raw")
    for s in SEEDS:
        for qi in range(4):
            for name, key in (("joint:full", "joint:full"), ("Dyn", "F"), ("SR", "SR"), ("A", "headkv:fisher")):
                x, y = new["seed"][s][qi]["res"][name], old["seed"][s][qi][key]
                if x["pred"] != y["pred"] or abs(x["kl"] - y["kl"]) > 1e-6:
                    print("REPRODUCTION DIFFERS", s, qi, name, x["kl"], y["kl"], x["pred"], "|", y["pred"], flush=True)
    print("probe done", flush=True)


if __name__ == "__main__":
    main()
