"""One GPU (started by ealaunch.py).  MODE=probe: the checks of PLAN.md section 4 on 2 calibration articles ->
results/probe.json.  MODE=run: stages calib -> dev -> (rest, if work/expand.json says so), one article per file, lock
files, resumable.  Evaluator, quantiser, arms A and D are imported unchanged.  Only work/calib.pt and work/test.pt of the
old study are read; the sealed confirmation set is never opened."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
DR_DIR = os.path.join(ROOT, "dynamic_refinement")
sys.path[:0] = [HERE, DR_DIR]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import drworker as DR  # noqa: E402  (-> ssworker -> worker, which claims the GPU before loading anything)
import engine as E  # noqa: E402
import drlib as D  # noqa: E402
import worker as W  # noqa: E402
import ealib as L  # noqa: E402

SW = DR.SW
SEEDS = (4242, 777)
FRAC = 0.05


def attention_of(e, art, q):
    """(original all-layer vector exactly as Dynamic D uses it, per-layer (32, Na))"""
    av = e.attention(art, q["ids"]).sum(0)[q["text"][0]:q["text"][1]].sum(0).cpu()
    per_layer = D.head_attention(e, art, q["ids"], q["text"]).sum(1).cpu()
    return av, per_layer


def masks_of(a, q, na, av, per_layer, tabs, si, fold):
    B = W.budget(a, FRAC)
    scores = L.chunk_scores(per_layer, na)
    arms = {"C": L.layer_local_mask(scores, B, na)}
    for n in L.EARLY:
        arms[f"E{n}"] = L.shared_mask(L.chunk_scores(per_layer[:n].sum(0), na), B, na)
    arms["D"] = DR.build("D", a, q, na, av, None, tabs, si, fold, None)
    arms["A"] = DR.build("A", a, q, na, av, None, tabs, si, fold, None)
    return arms, scores


def evaluate_article(e, R, stage, a, index, tabs, saved):
    out = dict(seed={})
    teachers, atts = None, None
    fold = f"fold{index % 2}" if stage == "calib" else "all"
    for si, seed in enumerate(SEEDS):
        e.R = R[si]
        art = e.prefill_article(a["ids"])
        na, B = art["na"], W.budget(a, FRAC)
        if teachers is None:  # exact cache: independent of the rotation
            teachers = [e.forced(e.cache(art, None), q["ids"], q["gold"], 1, False)[0] for q in a["questions"]]
            atts = [attention_of(e, art, q) for q in a["questions"]]
        qs = []
        for qi, q in enumerate(a["questions"]):
            av, per_layer = atts[qi]
            arms, scores = masks_of(a, q, na, av, per_layer, tabs, si, fold)
            cells = B * 512
            for n, m in arms.items():
                want = cells - L.trim_count(na) if n == "C" else cells
                assert int(m.sum()) == want, (n, int(m.sum()), want)
            e32 = L.shared_mask(L.chunk_scores(per_layer.sum(0), na), B, na)
            res = SW.evaluate(e, art, q, teachers[qi], arms, True)
            for n, m in arms.items():
                res[n]["stats"] = L.stats(m, arms["D"], q["ans_tok"])
            old = saved["seed"][seed][qi]["res"]
            repro = {n: dict(pred_differ=res[n]["pred"] != old[n]["pred"], kl_diff=abs(res[n]["kl"] - old[n]["kl"]))
                     for n in ("A", "D")}
            qs.append(dict(res=res, repro=repro, e32_cells_differ=int((e32 ^ arms["D"]).sum()), scores=scores.float(),
                           lq=len(q["ids"])))
        out["seed"][seed] = qs
        del art
    e.R = R[0]
    out.update(na=na, B=B, meta=dict(shared=L.meta_bytes(na, 2), local=L.meta_bytes(na, 64)), trim=L.trim_count(na))
    return out


def saved_of(stage, i):
    return torch.load(os.path.join(DR_DIR, "work", "calib" if stage == "calib" else "test", f"{i}.pt"), weights_only=False)


def causality(e, art, q, na, B):
    """noise in the exact K/V of layers >= N must not change anything computed from layers < N"""
    _, base = attention_of(e, art, q)
    out = {}
    gen = torch.Generator(e.dev).manual_seed(0)
    for n in L.EARLY:
        noisy = dict(art, exact=[kv if l < n else tuple(
            (torch.randn(x.shape, generator=gen, device=e.dev) * x.float().std()).to(x.dtype) for x in kv)
            for l, kv in enumerate(art["exact"])])
        _, got = attention_of(e, noisy, q)
        score = lambda p: L.chunk_scores(p, na)
        out[n] = dict(
            earlier_layers_bitwise_equal=bool(torch.equal(got[:n], base[:n])),
            later_layers_changed=bool(not torch.equal(got[n:], base[n:])),
            early_mask_equal=bool(torch.equal(L.shared_mask(score(got[:n].sum(0)), B, na),
                                              L.shared_mask(score(base[:n].sum(0)), B, na))),
            local_mask_earlier_layers_equal=bool(torch.equal(L.layer_local_mask(score(got), B, na, False)[:n],
                                                             L.layer_local_mask(score(base), B, na, False)[:n])))
    return out


def probe(e, R, data, tabs):
    arts, out = data["calib"], dict(articles=[])
    for i in (0, 1):
        W.check_gpu()
        t0 = time.time()
        r = evaluate_article(e, R, "calib", arts[i], i, tabs, saved_of("calib", i))
        secs = time.time() - t0
        qs = [q for s in SEEDS for q in r["seed"][s]]
        out["articles"].append(dict(
            seconds=secs, na=r["na"], B=r["B"], trim=r["trim"],
            pred_differ={n: sum(q["repro"][n]["pred_differ"] for q in qs) for n in ("A", "D")},
            max_kl_diff={n: max(q["repro"][n]["kl_diff"] for q in qs) for n in ("A", "D")},
            e32_cells_differ=sum(q["e32_cells_differ"] for q in qs),
            res={n: dict(em=sum(q["res"][n]["em"] for q in qs) / len(qs), kl=sum(q["res"][n]["kl"] for q in qs) / len(qs),
                         shared=float(sum(q["res"][n]["stats"]["shared"].sum() for q in qs)
                                      / sum(q["res"]["D"]["stats"]["cells"].sum() for q in qs)))
                 for n in qs[0]["res"]}))
    e.R = R[0]
    a, q = arts[0], arts[0]["questions"][0]
    art = e.prefill_article(a["ids"])
    na, B = art["na"], W.budget(a, FRAC)
    out["causality"] = causality(e, art, q, na, B)
    av, per_layer = attention_of(e, art, q)
    scores = L.chunk_scores(per_layer, na)
    local = L.layer_local_mask(scores, B, na, False)
    out["local_layer_equals_single_layer_construction"] = all(
        torch.equal(local[l], L.shared_mask(scores[l], B, na)[l]) for l in range(L.NL))
    out["local_distinct_layer_masks"] = len({local[l].numpy().tobytes() for l in range(L.NL)})
    out["per_layer_sum_vs_original_max_rel"] = float(((per_layer.sum(0) - av).abs() / av.abs().clamp(min=1e-6)).max())
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    out["passed"] = bool(
        all(x["e32_cells_differ"] == 0 and not any(x["pred_differ"].values()) and max(x["max_kl_diff"].values()) == 0
            for x in out["articles"])
        and all(all(c.values()) for c in out["causality"].values())
        and out["local_layer_equals_single_layer_construction"] and out["local_distinct_layer_masks"] > 1)
    json.dump(out, open(os.path.join(HERE, "results", "probe.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def stage(e, R, name, todo, data, tabs, deadline):
    """todo: article indices of calib.pt (stage calib) or test.pt (dev, rest)"""
    src = "calib" if name == "calib" else "test"
    out_dir = os.path.join(OUT, src)
    os.makedirs(out_dir, exist_ok=True)
    for k, i in enumerate(todo):
        path = f"{out_dir}/{i}"
        if os.path.exists(path + ".pt") or not W.claim(path + ".lock"):
            continue
        if time.time() > deadline:
            os.remove(path + ".lock")
            sys.exit(0)
        W.check_gpu()
        t0 = time.time()
        out = evaluate_article(e, R, name, data[src][i], i, tabs, saved_of(name, i))
        out["seconds"] = time.time() - t0
        out["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path + ".pt")
        os.remove(path + ".lock")
        if k < 3 or k % 16 == 0:
            print(f"{name} article {i} {out['seconds']:.1f}s peak {out['peak_gib']:.1f}G", flush=True)


def main():
    torch.set_grad_enabled(False)
    deadline = float(os.environ["DEADLINE"])
    data = {n: torch.load(os.path.join(ROOT, "work", n + ".pt"), weights_only=False) for n in ("calib", "test")}
    tabs = torch.load(os.path.join(DR_DIR, "work", "tables.pt"), weights_only=False)
    dev = json.load(open(os.path.join(HERE, "dev128.json")))
    e = E.Engine()
    R = SW.rotations(e)
    if os.environ["MODE"] == "probe":
        return probe(e, R, data, tabs)
    stage(e, R, "calib", range(64), data, tabs, deadline)
    stage(e, R, "dev", dev, data, tabs, deadline)
    path = os.path.join(OUT, "expand.json")
    while not os.path.exists(path):
        if time.time() > deadline:
            return
        time.sleep(5)
    if json.load(open(path))["expand"]:
        stage(e, R, "rest", [i for i in range(512) if i not in set(dev)], data, tabs, deadline)


if __name__ == "__main__":
    main()
