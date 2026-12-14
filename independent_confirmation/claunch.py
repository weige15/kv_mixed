"""Coordinator (CPU).  One cworker.py on each GPU that has had no process for 60 s (at most 4, CLAUDE.md), builds the
static tables when the sensitivity stage is complete, stops at 60 minutes wall-clock (the check counts against it).
Usage: claunch.py check | claunch.py run"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "strong_static")]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import sslib as S  # noqa: E402
from launcher import MAX, PY, free_gpus  # noqa: E402

N = dict(sens=64, test=247)
MINUTES, SETTLE = 60, 60


def done(stage):
    d = os.path.join(OUT, stage)
    return sum(f.endswith(".pt") for f in os.listdir(d)) if os.path.isdir(d) else 0


def start(uuid, mode, deadline, log):
    env = dict(os.environ, MY_UUID=uuid, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", DEADLINE=str(deadline), MODE=mode,
               PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    return subprocess.Popen([PY, "-u", "cworker.py"], cwd=HERE, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def settled():
    """GPUs that had no process both now and SETTLE seconds ago"""
    a = set(free_gpus())
    time.sleep(SETTLE)
    return [u for u in free_gpus() if u in a]


def check():
    while not (free := settled()):
        print(time.strftime("%H:%M"), "no free GPU, waiting", flush=True)
    t0 = time.time()
    rc = start(free[0], "check", t0 + 900, os.path.join(OUT, "logs", "check.log")).wait(timeout=900)
    json.dump(dict(seconds=time.time() - t0, rc=rc), open(os.path.join(OUT, "check_clock.json"), "w"))
    print("check rc", rc, f"{time.time() - t0:.0f}s", flush=True)


def build_tables():
    rows = [torch.load(os.path.join(OUT, "sens", f"{i}.pt"), weights_only=False) for i in range(N["sens"])]
    torch.save({"all": [S.tables(rows, si) for si in range(3)]}, os.path.join(OUT, "tables.tmp"))
    os.replace(os.path.join(OUT, "tables.tmp"), os.path.join(OUT, "tables.pt"))


def run():
    used = json.load(open(os.path.join(OUT, "check_clock.json")))["seconds"]
    clock = os.path.join(OUT, "clock.json")  # a restart keeps the original limit
    info = json.load(open(clock)) if os.path.exists(clock) else None
    kids, k, fails, last, idle_since = {}, 0, 0, 0, {}
    while done("test") < N["test"]:
        now = time.time()
        if info and now > info["deadline"]:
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
        if not os.path.exists(os.path.join(OUT, "tables.pt")) and done("sens") == N["sens"]:
            build_tables()
            print(time.strftime("%H:%M"), "wrote tables.pt", flush=True)
        free = [u for u in free_gpus() if u not in kids]
        idle_since = {u: idle_since.get(u, now) for u in free}
        for u in [u for u in free if now - idle_since[u] >= SETTLE][:MAX - len(kids)]:
            if info is None:
                t0 = time.time()
                info = dict(start=t0, deadline=t0 + 60 * MINUTES - used)
                json.dump(info, open(clock, "w"))
            k += 1
            kids[u] = start(u, "run", info["deadline"] - 20, os.path.join(OUT, "logs", f"worker_{k}.log"))
            print(time.strftime("%H:%M"), "started worker", k, "on", u[:12], flush=True)
        if now - last > 180:
            print(time.strftime("%H:%M"), {s: done(s) for s in N}, "workers", len(kids), flush=True)
            last = now
        time.sleep(5)
    for p in kids.values():  # own children only
        try:
            p.wait(timeout=max(1, info["deadline"] - time.time()) if done("test") < N["test"] else 120)
        except subprocess.TimeoutExpired:
            p.terminate()
    json.dump(dict(info, end=time.time(), workers_started=k), open(clock, "w"))
    print(time.strftime("%H:%M"), "finished", {s: done(s) for s in N}, flush=True)


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    dict(check=check, run=run)[sys.argv[1]]()
