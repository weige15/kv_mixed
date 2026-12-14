"""Coordinator (CPU).  One drworker.py on each GPU that has had no process for 60 s (at most 4, CLAUDE.md); builds the
tables and the frozen selection between stages; stops its own workers MINUTES after the first one starts.
Usage: drlaunch.py [MINUTES] | drlaunch.py probe"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "work")
sys.path[:0] = [HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "strong_static")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sslib as S  # noqa: E402
from launcher import MAX, PY, free_gpus  # noqa: E402

N = dict(sens=64, calib=64, test=512)
SEEDS = (4242, 777)
SETTLE = 60


def done(stage):
    d = os.path.join(OUT, stage)
    return sum(f.endswith(".pt") for f in os.listdir(d)) if os.path.isdir(d) else 0


def write(name, obj):
    p = os.path.join(OUT, name)
    if name.endswith(".pt"):
        torch.save(obj, p + ".tmp")
    else:
        json.dump(obj, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def one_table(rows, si):
    t = S.tables(rows, si)
    num = sum(r["fisher"][si] for r in rows).sum(1)  # per slot, over all tokens
    t["slot"] = (num / sum(r["count"].sum() for r in rows)).numpy()
    return t


def make_tables(old, extra):
    """fold k scores calibration articles of parity k with the other half of the 64 old ones; '+' adds the 64 new ones"""
    out = {}
    for k, rows in dict(fold0=old[1::2], fold1=old[0::2], all=old).items():
        out[k] = [one_table(rows, si) for si in range(2)]
        out[k + "+"] = [one_table(rows + extra, si) for si in range(2)]
    return out


def build_tables():
    old = [torch.load(os.path.join(ROOT, "strong_static", "work", "sens", f"{i}.pt"), weights_only=False) for i in range(64)]
    extra = [torch.load(os.path.join(OUT, "sens", f"{i}.pt"), weights_only=False) for i in range(64)]
    write("tables.pt", make_tables(old, extra))


def select():
    """PLAN.md section 3: everything by calibration KL, averaged over the two seeds"""
    rows = [torch.load(os.path.join(OUT, "calib", f"{i}.pt"), weights_only=False) for i in range(64)]
    names = list(rows[0]["seed"][SEEDS[0]][0]["res"])
    table = {n: {k: {str(s): float(np.mean([q["res"][n][k] for r in rows for q in r["seed"][s]])) for s in SEEDS}
                 for k in ("kl", "em", "f1", "gold")} for n in names}
    kl = {n: (table[n]["kl"]["4242"] + table[n]["kl"]["777"]) / 2 for n in names}
    low = lambda c: min(c, key=kl.get)
    E = low(["E-raw", "E-norm", "E-chunk"])
    write("selection.json", dict(
        E_variant=E[2:], primary_static=low(["joint:full", "A", "B"]),
        primary_new_dynamic=low(["C", "D", E, "F"]).replace(E, "E"),
        primary_dynamic=low(["Dyn", "C", "D", E, "F"]).replace(E, "E"), calib_kl=kl, calib=table))
    print("selection", {k: v for k, v in json.load(open(os.path.join(OUT, "selection.json"))).items() if k != "calib"},
          flush=True)


def start(uuid, deadline, log, probe=False):
    env = dict(os.environ, MY_UUID=uuid, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", DEADLINE=str(deadline),
               PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if probe:
        env["PROBE"] = "1"
    return subprocess.Popen([PY, "-u", "drworker.py"], cwd=HERE, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def run_probe():
    a = set(free_gpus())
    time.sleep(SETTLE)
    u = next(u for u in free_gpus() if u in a)
    t0 = time.time()
    rc = start(u, t0 + 900, os.path.join(OUT, "logs", "probe.log"), probe=True).wait(timeout=900)
    write("probe.json", dict(seconds=time.time() - t0, rc=rc))
    print("probe rc", rc, f"{time.time() - t0:.0f}s", flush=True)


def main():
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    if sys.argv[1:] == ["probe"]:
        return run_probe()
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 45
    kids, k, fails, last = {}, 0, 0, 0
    clock = os.path.join(OUT, "clock.json")  # a restart keeps the original time limit
    deadline = json.load(open(clock))["deadline"] if os.path.exists(clock) else None
    idle_since = {}
    steps = [("tables.pt", "sens", build_tables), ("selection.json", "calib", select)]
    while done("test") < N["test"]:
        now = time.time()
        if deadline and now > deadline:
            print(time.strftime("%H:%M"), "time limit reached", flush=True)
            break
        for u, p in list(kids.items()):
            if p.poll() is not None:
                del kids[u]
                fails += p.returncode not in (0, 75)
                print(time.strftime("%H:%M"), "worker ended rc", p.returncode, flush=True)
        if fails > 4:
            print("too many failed workers", flush=True)
            break
        for name, stage, fn in steps:
            if not os.path.exists(os.path.join(OUT, name)) and done(stage) == N[stage]:
                fn()
                print(time.strftime("%H:%M"), "wrote", name, flush=True)
        free = [u for u in free_gpus() if u not in kids]
        idle_since = {u: idle_since.get(u, now) for u in free}
        for u in [u for u in free if now - idle_since[u] >= SETTLE][:MAX - len(kids)]:
            if deadline is None:
                t0 = time.time()
                deadline = t0 + 60 * minutes
                write("clock.json", dict(start=t0, deadline=deadline))
            k += 1
            kids[u] = start(u, deadline - 20, os.path.join(OUT, "logs", f"worker_{k}.log"))
            print(time.strftime("%H:%M"), "started worker", k, "on", u[:12], flush=True)
        if now - last > 300:
            print(time.strftime("%H:%M"), {s: done(s) for s in N}, "workers", len(kids), flush=True)
            last = now
        time.sleep(5)
    for p in kids.values():  # own children only
        try:
            p.wait(timeout=max(1, deadline - time.time()) if done("test") < N["test"] else 120)
        except subprocess.TimeoutExpired:
            p.terminate()
    info = json.load(open(clock))
    write("clock.json", dict(info, end=time.time(), workers_started=k))
    print(time.strftime("%H:%M"), "finished", {s: done(s) for s in N}, flush=True)


if __name__ == "__main__":
    main()
