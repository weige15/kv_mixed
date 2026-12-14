"""Coordinator (CPU).  Keeps one ssworker.py on each completely free GPU (at most 4, CLAUDE.md), builds the tables and the
selections between stages (PLAN.md section 4) and stops all of its own workers MINUTES after the first one starts.
Usage: sslaunch.py [MINUTES]"""
import json
import os
import subprocess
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

import sslib as S  # noqa: E402
from launcher import MAX, PY, free_gpus  # noqa: E402

N = dict(sens=64, screen=64, gen=64, test=512)
SEEDS = (4242, 777)
SETTLE = 60  # a GPU must have had no process for this long: gaps between another user's back-to-back jobs


def done(stage):
    d = os.path.join(OUT, stage)
    return sum(f.endswith(".pt") for f in os.listdir(d)) if os.path.isdir(d) else 0


def load(stage):
    return [torch.load(os.path.join(OUT, stage, f"{i}.pt"), weights_only=False) for i in range(N[stage])]


def write(name, obj):
    p = os.path.join(OUT, name)
    if name.endswith(".pt"):
        torch.save(obj, p + ".tmp")
    else:
        json.dump(obj, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def build_tables():
    rows = load("sens")
    fits = dict(fold0=rows[1::2], fold1=rows[0::2], all=rows)  # fold k scores articles of parity k with the other half
    write("tables.pt", {k: [S.tables(v, si) for si in range(2)] for k, v in fits.items()})


def mean(rows, name, key):
    return float(np.mean([q[name][key] for r in rows for s in SEEDS for q in r["seed"][s]]))


def shortlist():
    rows = load("screen")
    table = {n: {f"{k}_{s}": float(np.mean([q[n][k] for r in rows for q in r["seed"][s]])) for k in ("kl", "gold") for s in SEEDS}
             | {k: mean(rows, n, k) for k in ("kl", "gold")} for n in rows[0]["seed"][SEEDS[0]][0]}
    top = sorted(S.STATIC, key=lambda n: table[n]["kl"])[:4]
    write("shortlist.json", dict(gen=top + ["F", "SR"], top=top, screen=table))
    print("shortlist", [(n, round(table[n]["kl"], 4)) for n in top], "F", round(table["F"]["kl"], 4), flush=True)


def select():
    sh = json.load(open(os.path.join(OUT, "shortlist.json")))
    rows = load("gen")
    s1 = sh["top"][0]
    s2 = max(sh["top"][1:], key=lambda n: (mean(rows, n, "f1"), -sh["screen"][n]["kl"]))
    pos = next(n for n in sorted(S.POSITION, key=lambda n: sh["screen"][n]["kl"]) if n not in (s1, s2))
    test = [(s1, 0.05), (s2, 0.05), (pos, 0.05), (s1, 0.10), (s1, 0.25), ("SR", 0.05)]
    write("selection.json", dict(S1=s1, S2=s2, SPos=pos, test=test))
    print("selection", s1, s2, pos, flush=True)


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    kids, k, fails, last = {}, 0, 0, 0
    clock = os.path.join(OUT, "clock.json")  # a restart keeps the original time limit
    deadline = json.load(open(clock))["deadline"] if os.path.exists(clock) else None
    idle_since = {}
    steps = [("tables.pt", "sens", build_tables), ("shortlist.json", "screen", shortlist), ("selection.json", "gen", select)]
    while done("test") < N["test"]:
        now = time.time()
        if deadline and now > deadline:
            print(time.strftime("%H:%M"), "time limit reached", flush=True)
            break
        for u, p in list(kids.items()):
            if p.poll() is not None:
                del kids[u]
                fails += p.returncode not in (0, 75)  # 75 = left the GPU to somebody else
                print(time.strftime("%H:%M"), "worker ended rc", p.returncode, flush=True)
        if fails > 6:
            print("too many failed workers", flush=True)
            break
        for name, stage, fn in steps:
            if not os.path.exists(os.path.join(OUT, name)) and done(stage) == N[stage]:
                fn()
                print(time.strftime("%H:%M"), "wrote", name, flush=True)
        free = [u for u in free_gpus() if u not in kids]
        idle_since = {u: idle_since.get(u, now) for u in free}
        if len(kids) < MAX:
            for u in [u for u in free if now - idle_since[u] >= SETTLE][:MAX - len(kids)]:
                if deadline is None:
                    start = time.time()
                    deadline = start + 60 * minutes
                    write("clock.json", dict(start=start, deadline=deadline))
                k += 1
                env = dict(os.environ, MY_UUID=u, CUDA_VISIBLE_DEVICES=u, HF_HUB_OFFLINE="1", DEADLINE=str(deadline),
                           PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                log = open(os.path.join(OUT, "logs", f"worker_{k}.log"), "w")
                kids[u] = subprocess.Popen([PY, "-u", "ssworker.py"], cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
                print(time.strftime("%H:%M"), "started worker", k, "on", u[:12], flush=True)
        if now - last > 300:
            print(time.strftime("%H:%M"), {s: done(s) for s in N}, "workers", len(kids), flush=True)
            last = now
        time.sleep(10)
    for p in kids.values():  # own children only
        if p.poll() is None:
            try:
                p.wait(timeout=max(0, deadline - time.time()) if done("test") < N["test"] else 120)
            except subprocess.TimeoutExpired:
                p.terminate()
    end = time.time()
    clock = json.load(open(os.path.join(OUT, "clock.json")))
    write("clock.json", dict(clock, end=end, workers_started=k))
    print(time.strftime("%H:%M"), "finished", {s: done(s) for s in N}, flush=True)


if __name__ == "__main__":
    main()
