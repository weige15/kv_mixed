"""Coordinator (CPU).  One eaworker.py on each GPU that has had no process for 60 s (at most 4, CLAUDE.md).  One clock for
probe and run: 60 minutes wall from the first GPU process (PLAN.md section 8).  Usage: ealaunch.py probe | ealaunch.py run"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
sys.dont_write_bytecode = True

import eaanalyze as A  # noqa: E402
from launcher import MAX, PY, free_gpus  # noqa: E402

MINUTES, SETTLE = 60, 60
CLOCK = os.path.join(OUT, "clock.json")


def start(uuid, mode, deadline, log):
    env = dict(os.environ, MY_UUID=uuid, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", DEADLINE=str(deadline), MODE=mode,
               PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    return subprocess.Popen([PY, "-u", "eaworker.py"], cwd=HERE, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def clock():
    """a restart keeps the original limit"""
    if not os.path.exists(CLOCK):
        t0 = time.time()
        json.dump(dict(start=t0, deadline=t0 + 60 * MINUTES), open(CLOCK, "w"))
    return json.load(open(CLOCK))


def probe():
    while True:
        a = set(free_gpus())
        time.sleep(SETTLE)
        free = [u for u in free_gpus() if u in a]
        if free:
            break
        print(time.strftime("%H:%M"), "no free GPU, waiting", flush=True)
    info, t0 = clock(), time.time()
    rc = start(free[0], "probe", info["deadline"], os.path.join(OUT, "logs", "probe.log")).wait(timeout=900)
    json.dump(dict(seconds=time.time() - t0, rc=rc), open(os.path.join(OUT, "probe_clock.json"), "w"))
    print("probe rc", rc, f"{time.time() - t0:.0f}s", flush=True)


def done():
    s = A.article_sets()
    return {k: len(v) for k, v in s.items()}


def run():
    assert json.load(open(os.path.join(HERE, "results", "probe.json")))["passed"], "probe did not pass"
    info = clock()
    kids, k, fails, last, idle_since, expand = {}, 0, 0, 0, {}, None
    while True:
        now = time.time()
        if now > info["deadline"]:
            print(time.strftime("%H:%M"), "time limit reached", flush=True)
            break
        for u, p in list(kids.items()):
            if p.poll() is not None:
                del kids[u]
                fails += p.returncode not in (0, 75)  # 75 = left the GPU to somebody else
                print(time.strftime("%H:%M"), "worker ended rc", p.returncode, flush=True)
        if fails > 4:
            print("too many failed workers", flush=True)
            break
        n = done()
        if expand is None and n["dev"] == 128 and n["calib"] == 64:
            expand = A.screen()["expand"]
            print(time.strftime("%H:%M"), "dev-128 screen: expand", expand, flush=True)
        if expand is False or (expand and n["rest"] == 384):
            break
        free = [u for u in free_gpus() if u not in kids]
        idle_since = {u: idle_since.get(u, now) for u in free}
        for u in [u for u in free if now - idle_since[u] >= SETTLE][:MAX - len(kids)]:
            k += 1
            kids[u] = start(u, "run", info["deadline"] - 20, os.path.join(OUT, "logs", f"worker_{k}.log"))
            print(time.strftime("%H:%M"), "started worker", k, "on", u[:12], flush=True)
        if now - last > 120:
            print(time.strftime("%H:%M"), n, "workers", len(kids), flush=True)
            last = now
        time.sleep(5)
    for p in kids.values():  # own children only
        try:
            p.wait(timeout=max(1, min(180, info["deadline"] - time.time())))
        except subprocess.TimeoutExpired:
            p.terminate()
    json.dump(dict(info, end=time.time(), workers_started=k), open(CLOCK, "w"))
    print(time.strftime("%H:%M"), "finished", done(), flush=True)


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    dict(probe=probe, run=run)[sys.argv[1]]()
