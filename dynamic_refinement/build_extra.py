"""CPU.  64 more calibration articles from the unused part of the calibration pool: rebuild with data.py (N_CALIB = 128)
into a scratch directory, check that the first 64 and the test set are unchanged, keep articles 64..127."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.dont_write_bytecode = True

import torch  # noqa: E402

import data as D  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    D.WORK, D.N_CALIB = tmp, 128
    D.main()
    new = {n: torch.load(os.path.join(tmp, n + ".pt"), weights_only=False) for n in ("calib", "test")}
old = {n: torch.load(os.path.join(ROOT, "work", n + ".pt"), weights_only=False) for n in ("calib", "test")}
assert new["calib"][:64] == old["calib"] and new["test"] == old["test"]
extra = new["calib"][64:]
assert not {tuple(a["ids"]) for a in extra} & {tuple(a["ids"]) for a in old["calib"] + old["test"]}
os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
torch.save(extra, os.path.join(HERE, "work", "calib_extra.pt"))
print("saved", len(extra), "extra calibration articles; first 64 and test identical")
