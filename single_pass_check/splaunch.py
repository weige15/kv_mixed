"""Coordinator (CPU).  One command does the whole GPU part: pilot on one free GPU -> checks -> N from throughput (PLAN.md
section 7) -> up to 4 workers.  20 minutes wall from the first GPU process.  A restart keeps the original clock."""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [os.path.join(ROOT, "src")]
sys.dont_write_bytecode = True

from launcher import MAX, PY, free_gpus  # noqa: E402

MINUTES, SETTLE = 20, 60
CLOCK = os.path.join(OUT, "clock.json")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def start(uuid, mode, deadline, log):
    env = dict(os.environ, MY_UUID=uuid, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", DEADLINE=str(deadline), MODE=mode,
               PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    return subprocess.Popen([PY, "-u", "spworker.py"], cwd=HERE, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def settled():
    """GPUs without any process for SETTLE seconds"""
    a = set(free_gpus())
    time.sleep(SETTLE)
    return [u for u in free_gpus() if u in a]


def save(info):
    json.dump(info, open(CLOCK, "w"), indent=1)


def done():
    return len(glob.glob(os.path.join(OUT, "run", "*.pt")))


def main():
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    probe = os.path.join(HERE, "results", "probe.json")
    free = []
    while not free:
        free = settled()
        if not free:
            say("no free GPU, waiting")
    if os.path.exists(CLOCK):
        info = json.load(open(CLOCK))
    else:
        t0 = time.time()
        info = dict(start=t0, deadline=t0 + 60 * MINUTES, workers=[])
    save(info)

    def launch(uuid, mode):
        k = len(info["workers"])
        p = start(uuid, mode, info["deadline"] - 20, os.path.join(OUT, "logs", f"{mode}_{k}.log"))
        info["workers"].append(dict(gpu=uuid, mode=mode, start=time.time(), end=None, rc=None))
        save(info)
        say("started", mode, "worker", k, "on", uuid[:12])
        return k, p

    def finished(k, rc):
        info["workers"][k].update(end=time.time(), rc=rc)
        save(info)

    if not os.path.exists(probe):
        k, p = launch(free[0], "pilot")
        try:
            rc = p.wait(timeout=max(1, info["deadline"] - time.time()))
        except subprocess.TimeoutExpired:
            p.terminate()
            rc = p.wait()
        finished(k, rc)
        say("pilot rc", rc)
    assert os.path.exists(probe), "pilot produced no probe.json"
    pr = json.load(open(probe))
    if not pr["passed"]:  # PLAN.md amendment A1: only the joint-vs-split log-prob bound may have failed
        d = json.load(open(os.path.join(HERE, "results", "diag_prefill.json")))
        assert (d["evaluator_cache"]["argmax_differ"] == 0 and pr["scores_differ"] == 0 and pr["old_kl_max_diff"] < 1e-5
                and pr["cache_max_diff"] < 1e-2 and pr["identity_pred_differ"] == 0 and pr["identity_kl"] < 1e-3
                and pr["joint_argmax_differ"] == 0 and pr["first_token_differ"] == 0 and pr["first_kl_max"] < 1e-6
                and pr["pad_differ"] == 0 and all(all(c.values()) for c in pr["causality"].values())), "pilot checks failed"

    path = os.path.join(OUT, "n.json")
    if not os.path.exists(path):
        sec = sorted(pr["seconds"][1:])[len(pr["seconds"][1:]) // 2]
        ngpu = min(MAX, max(1, len(free_gpus())))
        remaining = info["deadline"] - time.time()
        need = 128 * sec / ngpu + 60  # 60 s: loading the weights
        json.dump(dict(n=128 if need <= .8 * remaining else 64, seconds_per_article=sec, gpus=ngpu, remaining=remaining,
                       projected=need), open(path, "w"), indent=1)
    plan = json.load(open(path))
    say("plan", plan)

    kids, idle_since, fails, last = {}, {}, 0, 0
    # cards that were already idle for SETTLE seconds before the pilot and are still empty count as settled
    now = time.time()
    idle_since = {u: now - SETTLE for u in free_gpus() if u in free}
    while True:
        now = time.time()
        for u, (k, p) in list(kids.items()):
            if p.poll() is not None:
                del kids[u]
                finished(k, p.returncode)
                fails += p.returncode not in (0, 75)  # 75 = left the GPU to somebody else
                say("worker", k, "ended rc", p.returncode, "done", done())
        if done() >= plan["n"] or now > info["deadline"] or fails > 2:
            break
        cur = [u for u in free_gpus() if u not in kids]
        idle_since = {u: idle_since.get(u, now) for u in cur}
        if plan["n"] - done() > 2 * len(kids):
            for u in [u for u in cur if now - idle_since[u] >= SETTLE][:MAX - len(kids)]:
                kids[u] = launch(u, "run")
        if now - last > 60:
            say("done", done(), "/", plan["n"], "workers", len(kids))
            last = now
        time.sleep(5)
    for k, p in kids.values():  # own children only
        try:
            p.wait(timeout=max(1, min(120, info["deadline"] - time.time())))
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()
        finished(k, p.returncode)
    info["end"] = time.time()
    save(info)
    say("finished", done(), "/", plan["n"], f"wall {(info['end'] - info['start']) / 60:.1f} min")


if __name__ == "__main__":
    main()
