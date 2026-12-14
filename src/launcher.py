"""Run stages one after another on whatever GPUs are completely free (CLAUDE.md), at most MAX at a time.
A worker that dies (e.g. somebody else's job landed on its card) is replaced; finished articles are kept.
Usage: python3 launcher.py test:512 reprefill:512 sweep:128"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.path.dirname(HERE), "work")
PY = os.path.expanduser("~/LM/.venv/bin/python")
MAX = 4


def smi(args):
    return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout


def free_gpus():
    busy = {l.split(",")[0].strip() for l in smi(["--query-compute-apps=gpu_uuid,pid"]).splitlines() if l}
    return [u.strip() for u in smi(["--query-gpu=uuid"]).splitlines() if u.strip() not in busy]


def main():
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    k = 0
    for spec in sys.argv[1:]:
        stage, n = spec.split(":")
        out = os.path.join(WORK, stage)
        os.makedirs(out, exist_ok=True)
        done = lambda: sum(f.endswith(".pt") for f in os.listdir(out))
        kids, fails = {}, 0
        print(time.strftime("%H:%M"), stage, "start", done(), "/", n, flush=True)
        last = time.time()
        while done() < int(n) or kids:
            for u, p in list(kids.items()):
                if p.poll() is not None:
                    del kids[u]
                    fails += p.returncode != 0
                    print(time.strftime("%H:%M"), stage, "worker ended rc", p.returncode, "done", done(), flush=True)
            if fails > 12:
                sys.exit(f"{stage}: too many failed workers")
            left = int(n) - done()
            if left > 2 * len(kids) and len(kids) < MAX:
                free = [u for u in free_gpus() if u not in kids]
                if free:
                    k += 1
                    env = dict(os.environ, MY_UUID=free[0], CUDA_VISIBLE_DEVICES=free[0], HF_HUB_OFFLINE="1",
                               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                    log = open(os.path.join(WORK, "logs", f"{stage}_{k}.log"), "w")
                    kids[free[0]] = subprocess.Popen([PY, "-u", "worker.py", stage, "0", "1"], cwd=HERE, env=env, stdout=log,
                                                     stderr=subprocess.STDOUT)
                    print(time.strftime("%H:%M"), stage, "started worker", k, "on", free[0][:12], "running", len(kids), flush=True)
            if time.time() - last > 600:
                print(time.strftime("%H:%M"), stage, done(), "/", n, "workers", len(kids), flush=True)
                last = time.time()
            time.sleep(20)
        print(time.strftime("%H:%M"), stage, "complete", flush=True)


if __name__ == "__main__":
    main()
