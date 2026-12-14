"""Which article positions keep 4 bits.  Every function returns a bool tensor (Na,) with exactly B True (CPU)."""
import math

import numpy as np
import torch

CHUNK = 32
D_RULES = ("front", "back", "split", "even")
F_VARIANTS = tuple(f"{q}-{l}-{u}" for q in ("block", "text", "last") for l in ("all", "upper") for u in ("token", "chunk"))


def chunks(na):
    return [(a, min(a + CHUNK, na)) for a in range(0, na, CHUNK)]


def take(order, B, na, base=None):
    """first positions of `order` (skipping the ones already in `base`) until B are set"""
    m = torch.zeros(na, dtype=torch.bool) if base is None else base.clone()
    left = B - int(m.sum())
    order = order[~m[order]]
    m[order[:left]] = True
    assert int(m.sum()) == B
    return m


def chunk_order(idx, na):
    c = chunks(na)
    return torch.cat([torch.arange(*c[i]) for i in idx])


def rule_order(rule, B, na):
    a = torch.arange(na)
    if rule == "front":
        return a
    if rule == "back":
        return a.flip(0)
    if rule == "split":
        return torch.stack([a, a.flip(0)], 1).flatten()[:na] if na % 2 == 0 else torch.cat(
            [torch.stack([a[:na // 2], a.flip(0)[:na // 2]], 1).flatten(), a[na // 2:na // 2 + 1]])
    n, nc = math.ceil(B / CHUNK), len(chunks(na))
    first = sorted({int(round(x)) for x in np.linspace(0, nc - 1, n)})
    return chunk_order(first + [i for i in range(nc) if i not in first], na)


def sink_recent(B, na):
    m = torch.zeros(na, dtype=torch.bool)
    m[:4] = True
    m[na - (B - 4):] = True
    assert int(m.sum()) == B
    return m


def random_chunks(B, na, seed):
    g = torch.Generator().manual_seed(seed)
    return take(chunk_order(torch.randperm(len(chunks(na)), generator=g).tolist(), na), B, na)


def attention(att, variant, B, text):
    """att (2, Lq, Na) from Engine.attention; text = (lo, hi) of the question words inside the question block"""
    q, layers, unit = variant.split("-")
    a = att.sum(0) if layers == "all" else att[1]
    a = a.sum(0) if q == "block" else a[text[0]:text[1]].sum(0) if q == "text" else a[-1]
    a, na = a.cpu(), att.shape[-1]
    if unit == "token":
        return take(a.argsort(descending=True, stable=True), B, na)
    score = torch.tensor([float(a[lo:hi].mean()) for lo, hi in chunks(na)])
    return take(chunk_order(score.argsort(descending=True, stable=True).tolist(), na), B, na)


def gold(B, na, ans_tok, span, rule):
    """answer chunks, then the rest of the evidence paragraph's chunks, then the position rule"""
    first = sorted({t // CHUNK for t in ans_tok})
    para = [i for i in range(span[0] // CHUNK, (span[1] - 1) // CHUNK + 1) if i not in first]
    pri = chunk_order(first + para, na)[:B]
    base = torch.zeros(na, dtype=torch.bool)
    base[pri] = True
    return take(rule_order(rule, B, na), B, na, base)


def layer_config(order, B, na):
    """(32, Na): B*32 article token-layers, whole layers in `order`, the last one partial (its last tokens)"""
    m = torch.zeros(32, na, dtype=torch.bool)
    left = B * 32
    for l in order:
        n = min(left, na)
        m[l, na - n:] = True
        left -= n
        if not left:
            break
    assert int(m.sum()) == B * 32
    return m
