"""Static allocation candidates (PLAN.md).  CPU.  A static mask is bool (32 layers, 2 K/V, 8 heads, Na) with exactly
B*512 True; it depends only on Na, B and tables estimated on calibration articles.  Position 0 (exact anyway) gets none."""
import numpy as np
import torch

NL, NKV, NSLOT, NB = 32, 8, 512, 20  # slot = (layer, K/V, head), flattened in that order
TAIL_EDGES = (0, 8, 16, 32, 64, 128, 256, 512)
FRONT_EDGES = (1, 4, 16, 32, 64, 128)
SINKS = (0, 3, 15, 31, 63)
POSITION = [f"pos:sink{s}" for s in SINKS] + ["pos:att", "pos:fisher"]
HEADWISE = ["head:fisher", "head:recon", "headkv:fisher"]
KVASYM = ["kv:100", "kv:75", "kv:25", "kv:0"]
JOINT = ["joint:full", "joint:factor", "joint:layerkv", "joint:shrunk", "joint:recon"]
STATIC = POSITION + HEADWISE + KVASYM + JOINT


def bucket_positions(na):
    """20 position arrays partitioning 1..na-1, each in filling order (tail buckets latest first)"""
    front = [np.arange(a, b) for a, b in zip(FRONT_EDGES[:-1], FRONT_EDGES[1:])]
    mid = np.array_split(np.arange(FRONT_EDGES[-1], na - TAIL_EDGES[-1]), 8)
    tail = [np.arange(na - 1 - a, na - 1 - b, -1) for a, b in zip(TAIL_EDGES[:-1], TAIL_EDGES[1:])]
    out = front + mid + tail
    assert len(out) == NB and sum(map(len, out)) == na - 1
    return out


def sink_recent_positions(sink, n, na):
    """first `sink` positions after BOS, the rest the last ones"""
    s = min(sink, n)
    return np.concatenate([np.arange(1, 1 + s), np.arange(na - (n - s), na)])


def same_for_all(pos, na):
    m = torch.zeros(na, dtype=torch.bool)
    m[torch.from_numpy(pos.copy())] = True
    return m.expand(NL, 2, NKV, na)


def fill(order, B, na, buckets):
    """order: iterable of (slot, bucket) by priority; fill exactly B*NSLOT cells"""
    m = np.zeros((NSLOT, na), dtype=bool)
    left = B * NSLOT
    for s, b in order:
        p = buckets[b][:left]
        m[s, p] = True
        left -= len(p)
        if not left:
            break
    assert left == 0 and int(m.sum()) == B * NSLOT
    return torch.from_numpy(m).view(NL, 2, NKV, na)


def greedy(V, B, na, buckets):
    """V (512, 20): benefit per token of upgrading one slot in one bucket (all cells cost the same)"""
    order = np.argsort(-V, axis=None, kind="stable")
    return fill(zip(*np.unravel_index(order, V.shape)), B, na, buckets)


def whole_groups(score, B, na):
    """score (n_groups,) with groups either heads (256: K and V together) or slots (512).  Whole groups in score order, all
    positions; the last, partial one takes its latest positions."""
    n = len(score)
    m = np.zeros((NSLOT, na), dtype=bool)
    left = B * NSLOT
    for g in np.argsort(-score, kind="stable"):
        if n == 512:
            slots = [g]
        else:
            l, h = divmod(int(g), NKV)
            slots = [l * 16 + h, l * 16 + NKV + h]
        for i, s in enumerate(slots):
            want = min(na - 1, left // (len(slots) - i))
            m[s, na - want:] = True
            left -= want
        if not left:
            break
    assert left == 0 and int(m.sum()) == B * NSLOT
    return torch.from_numpy(m).view(NL, 2, NKV, na)


def mask(name, na, B, T):
    """T = dict(fisher=(512, 20), recon=(512, 20), att=(20,)) of benefit / attention per token"""
    fam, arg = name.split(":")
    buckets = bucket_positions(na)
    size = np.array([len(b) for b in buckets])
    if fam == "pos":
        if arg.startswith("sink"):
            return same_for_all(sink_recent_positions(int(arg[4:]), B, na), na)
        prof = T["att"] if arg == "att" else T["fisher"].mean(0)
        order = np.concatenate([buckets[b] for b in np.argsort(-prof, kind="stable")])
        return same_for_all(order[:B], na)
    if fam in ("head", "headkv"):
        slot = (T[arg] * size).sum(1)  # total benefit of the whole slot
        score = slot.reshape(NL, 2, NKV).sum(1).reshape(-1) if fam == "head" else slot
        return whole_groups(score, B, na)
    if fam == "kv":
        nk = round(2 * B * int(arg) / 100)
        m = torch.zeros(NL, 2, NKV, na, dtype=torch.bool)
        for kv, n in enumerate((nk, 2 * B - nk)):
            m[:, kv] = same_for_all(sink_recent_positions(3, n, na), na)[:, 0]
        assert int(m.sum()) == B * NSLOT
        return m
    F = np.clip(T["fisher"], 0, None) + 1e-12 * T["fisher"].max()
    factor = F.mean(1, keepdims=True) * F.mean(0, keepdims=True) / F.mean()
    V = dict(full=F, factor=factor, shrunk=np.sqrt(F * factor), recon=T["recon"],
             layerkv=np.repeat(F.reshape(NL, 2, NKV, NB).mean(2), NKV, axis=1).reshape(NSLOT, NB))[arg]
    return greedy(V, B, na, buckets)


def tables(rows, seed_index):
    """rows: per-article dicts written by the `sens` stage"""
    out = {}
    for k in ("fisher", "recon"):
        num = sum(r[k][seed_index] for r in rows)  # sum over tokens of the bucket
        den = sum(r["count"] for r in rows)
        out[k] = (num / den).numpy().reshape(NSLOT, NB)
    att = sum(r["att"] for r in rows)
    out["att"] = (att / sum(r["count"] for r in rows)).numpy()
    return out
