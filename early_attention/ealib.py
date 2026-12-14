"""Masks and mask statistics of PLAN.md section 2 (CPU).  Chunk scores are (nc,) means of attention over 32-token
chunks, position 0 included in the mean and dropped from the order, exactly as drlib.chunk_order does for Dynamic D."""
import math

import torch

import masks as M

NL, NKV, NH = 32, 8, 8
EARLY = (4, 8, 16)


def chunk_scores(att, na):
    """att (..., Na) -> (..., nc)"""
    return torch.stack([att[..., lo:hi].mean(-1) for lo, hi in M.chunks(na)], -1)


def order_from_scores(score, na):
    order = M.chunk_order(score.argsort(descending=True, stable=True).tolist(), na)
    return order[order != 0]


def n_k(B):
    return round(1.5 * B)


def shared_mask(score, B, na):
    """one chunk score vector -> the same K and V positions in every layer and head (Dynamic D construction)"""
    order = order_from_scores(score, na)
    m = torch.zeros(NL, 2, NKV, na, dtype=torch.bool)
    m[:, 0, :, order[:n_k(B)]] = True
    m[:, 1, :, order[:2 * B - n_k(B)]] = True
    return m


def meta_bytes(na, n_masks):
    """per mask: chunk bitmap + 2-byte index of the partially filled chunk"""
    return n_masks * (math.ceil(len(M.chunks(na)) / 8) + 2)


def trim_count(na):
    """4-bit cells (32 bytes each) that pay for the 62 extra per-layer masks"""
    return math.ceil((meta_bytes(na, 64) - meta_bytes(na, 2)) / 32)


def layer_local_mask(scores, B, na, trim=True):
    """scores (32, nc): layer l uses row l only"""
    m = torch.zeros(NL, 2, NKV, na, dtype=torch.bool)
    orders = [order_from_scores(scores[l], na) for l in range(NL)]
    for l, order in enumerate(orders):
        m[l, 0, :, order[:n_k(B)]] = True
        m[l, 1, :, order[:2 * B - n_k(B)]] = True
    if trim:
        for i in range(trim_count(na)):
            turn, back = divmod(i, NL)
            l = NL - 1 - back
            m[l, 1, turn, orders[l][2 * B - n_k(B) - 1]] = False
    return m


def stats(m, dyn, ans_tok):
    """per layer (32,): answer-token coverage of K and V, 4-bit cells, cells shared with Dynamic D"""
    a = torch.tensor(ans_tok)
    return dict(cover_k=m[:, 0][..., a].float().mean((1, 2)), cover_v=m[:, 1][..., a].float().mean((1, 2)),
                cells=m.sum((1, 2, 3)), shared=(m & dyn).sum((1, 2, 3)), pos0=int(m[..., 0].sum()),
                k_cells=int(m[:, 0].sum()))
