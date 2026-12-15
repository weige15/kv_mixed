"""Coordinator (CPU).  Pilot on one free GPU -> checks -> N from throughput (PLAN.md section 4) -> up to 4 workers.
45 minutes wall from the first GPU process.  A restart keeps the original clock."""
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

MINUTES, SETTLE = 45, 60
CLOCK = os.path.join(OUT, "clock.json")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def settled():
    """GPUs without any process for SETTLE seconds"""
    a = set(free_gpus())
    time.sleep(SETTLE)
    return [u for u in free_gpus() if u in a]


def save(info):
    json.dump(info, open(CLOCK, "w"), indent=1)


def done():
    return len(glob.glob(os.path.join(OUT, "run16k", "*.pt"))) + len(glob.glob(os.path.join(OUT, "run4k", "*.pt")))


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
        env = dict(os.environ, MY_UUID=uuid, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", MODE=mode,
                   DEADLINE=str(info["deadline"] - 90), PYTHONDONTWRITEBYTECODE="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([PY, "-u", "lcworker.py"], cwd=HERE, env=env,
                             stdout=open(os.path.join(OUT, "logs", f"{mode}_{k}.log"), "w"), stderr=subprocess.STDOUT)
        info["workers"].append(dict(gpu=uuid, mode=mode, pid=p.pid, start=time.time(), end=None, rc=None))
        save(info)
        say("started", mode, "worker", k, "pid", p.pid, "on", uuid[:12])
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
    assert pr["passed"], "pilot checks failed"

    path = os.path.join(OUT, "n.json")
    if not os.path.exists(path):
        med = lambda x: sorted(x[1:])[len(x[1:]) // 2]
        ngpu = min(MAX, max(1, len(free_gpus())))
        remaining = info["deadline"] - time.time()
        sec16, sec4 = med(pr["sec16"]), med(pr["sec4"])
        need = 64 * (sec16 + sec4) / ngpu + 90
        json.dump(dict(n=64 if need <= .8 * remaining else 32, sec16=sec16, sec4=sec4, gpus=ngpu, remaining=remaining,
                       projected_64=need), open(path, "w"), indent=1)
    plan = json.load(open(path))
    say("plan", plan)

    kids, idle_since, fails, last = {}, {}, 0, 0
    idle_since = {u: time.time() - SETTLE for u in free_gpus() if u in free}
    while True:
        now = time.time()
        for u, (k, p) in list(kids.items()):
            if p.poll() is not None:
                del kids[u]
                finished(k, p.returncode)
                fails += p.returncode not in (0, 75)  # 75 = left the GPU to somebody else
                say("worker", k, "ended rc", p.returncode, "done", done())
        if done() >= 2 * plan["n"] or now > info["deadline"] - 90 or fails > 2:
            break
        cur = [u for u in free_gpus() if u not in kids]
        idle_since = {u: idle_since.get(u, now) for u in cur}
        if 2 * plan["n"] - done() > 2 * len(kids):
            for u in [u for u in cur if now - idle_since[u] >= SETTLE][:MAX - len(kids)]:
                kids[u] = launch(u, "run")
        if now - last > 60:
            say("done", done(), "/", 2 * plan["n"], "workers", len(kids))
            last = now
        time.sleep(5)
    for k, p in kids.values():  # own children only
        try:
            p.wait(timeout=max(1, info["deadline"] - time.time()))
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()
        finished(k, p.returncode)
    info["end"] = time.time()
    save(info)
    say("finished", done(), "/", 2 * plan["n"], f"wall {(info['end'] - info['start']) / 60:.1f} min")


if __name__ == "__main__":
    main()
