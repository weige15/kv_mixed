"""Run xworker.py on completely free GPUs (CLAUDE.md), at most 4.  Usage: xlaunch.py STAGE N_ARTICLES"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.dont_write_bytecode = True
from launcher import MAX, PY, free_gpus  # noqa: E402


def main():
    stage, n = sys.argv[1], int(sys.argv[2])
    out, logs = os.path.join(HERE, "work", stage), os.path.join(HERE, "work", "logs")
    os.makedirs(out, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    done = lambda: sum(f.endswith(".pt") for f in os.listdir(out))
    kids, fails, k, last = {}, 0, 0, 0
    while done() < n or kids:
        for u, p in list(kids.items()):
            if p.poll() is not None:
                del kids[u]
                fails += p.returncode != 0
                print(time.strftime("%H:%M"), "worker ended rc", p.returncode, "done", done(), flush=True)
        if fails > 8:
            for p in kids.values():
                p.terminate()  # own children only
            sys.exit("too many failed workers")
        if n - done() > 2 * len(kids) and len(kids) < MAX:
            free = [u for u in free_gpus() if u not in kids]
            if free:
                k += 1
                env = dict(os.environ, MY_UUID=free[0], CUDA_VISIBLE_DEVICES=free[0], HF_HUB_OFFLINE="1",
                           PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                log = open(os.path.join(logs, f"{stage}_{k}.log"), "w")
                kids[free[0]] = subprocess.Popen([PY, "-u", "xworker.py", stage], cwd=HERE, env=env, stdout=log,
                                                 stderr=subprocess.STDOUT)
                print(time.strftime("%H:%M"), "started worker", k, "on", free[0][:12], flush=True)
        if time.time() - last > 600:
            print(time.strftime("%H:%M"), stage, done(), "/", n, "workers", len(kids), flush=True)
            last = time.time()
        time.sleep(60 if not kids else 20)
    print(time.strftime("%H:%M"), stage, "complete", flush=True)


if __name__ == "__main__":
    main()
