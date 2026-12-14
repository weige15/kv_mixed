"""Per-budget choice of attention variant / static position rule / layer order / strongest static, calibration only.
Writes selection.json (PLAN.md: highest EM, ties by F1 then KL).  CPU."""
import glob
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FRACS = (0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def main():
    rows = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(HERE, "work", "xcalib", "*.pt")))]
    assert len(rows) == 64, len(rows)
    res = [q["res"] for r in rows for q in r["q"]]

    def score(n):
        m = lambda k: float(np.mean([r[n][k] for r in res]))
        return (round(m("em"), 9), round(m("f1"), 9), -m("kl"))

    sel = dict(budgets={}, table={})
    for f in FRACS:
        names = [n[: -len(f"@{f}")] for n in res[0] if n.endswith(f"@{f}")]
        sc = {n: score(f"{n}@{f}") for n in names}
        best = lambda pre: max((n for n in names if n.startswith(pre)), key=sc.get)
        static = max((n for n in names if n == "SR" or n.startswith(("P:", "I:"))), key=sc.get)
        sel["budgets"][str(f)] = dict(F=best("F:")[2:], P=best("P:")[2:], I=best("I:")[2:], S=static)
        sel["table"][str(f)] = {n: dict(em=100 * v[0], f1=100 * v[1], kl=-v[2]) for n, v in sc.items()}
    json.dump(sel, open(os.path.join(HERE, "selection.json"), "w"), indent=1)
    print(json.dumps(sel["budgets"], indent=1))


if __name__ == "__main__":
    main()
