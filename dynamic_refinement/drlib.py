"""Masks of the new methods (PLAN.md section 2).  A mask is bool (32 layers, 2 K/V, 8 KV heads, Na) on the CPU;
slot = layer * 16 + kv * 8 + head, the flattening order of sslib."""
import numpy as np
import torch

import engine as E
import masks as M
import sslib as S

NL, NKV, NSLOT, HD, CHUNK = 32, 8, 512, 128, 32


def head_attention(e, art, qids, text):
    """Engine.attention kept per layer and KV head (summed over its 4 query heads and the question words) -> (32, 8, Na)"""
    na, lq = art["na"], len(qids)
    lo, hi = text
    n = hi - lo
    e.qcap = {}
    e._run(torch.tensor(qids, device=e.dev)[None], e.cache(art, None))
    cap, e.qcap = e.qcap, None
    cos, sin = e.rope(torch.arange(na, na + lq, device=e.dev))
    causal = torch.ones(lq, na + lq, dtype=torch.bool, device=e.dev).tril(na)[lo:hi]
    out = torch.zeros(NL, NKV, na, device=e.dev)
    for l in range(NL):
        kq = e.rotate(cap[l, "k"][0].view(lq, NKV, HD), cos, sin)
        K = torch.cat([art["exact"][l][0][0].float(), kq.transpose(0, 1)], 1)
        q = e.rotate(cap[l, "q"][0].view(lq * 4, NKV, HD), cos.repeat_interleave(4, 0), sin.repeat_interleave(4, 0))
        q = q.view(lq, 32, HD)[lo:hi]
        for g in range(NKV):
            sc = q[:, 4 * g:4 * g + 4].reshape(n * 4, HD) @ K[g].T / HD ** 0.5
            sc = sc.view(n, 4, -1).masked_fill(~causal[:, None], float("-inf")).softmax(-1)
            out[l, g] = sc.sum((0, 1))[:na]
    return out


def chunk_order(av, na):
    """positions in the order of the locked Dynamic Attention variant (chunk mean of av), position 0 dropped"""
    score = torch.tensor([float(av[lo:hi].mean()) for lo, hi in M.chunks(na)])
    order = M.chunk_order(score.argsort(descending=True, stable=True).tolist(), na)
    return order[order != 0]


def kv_split(order, B, na, nk):
    """K: the first nk positions of `order` in every layer and head; V: the first 2B - nk"""
    m = torch.zeros(NL, 2, NKV, na, dtype=torch.bool)
    m[:, 0, :, order[:nk]] = True
    m[:, 1, :, order[:2 * B - nk]] = True
    return m


def chunk_mean(a):
    """(..., Na) -> (..., n_chunks), position 0 not counted"""
    na = a.shape[-1]
    idx = torch.arange(na) // CHUNK
    size = torch.bincount(idx[1:]).float()
    a = a.float().clone()
    a[..., 0] = 0
    return torch.zeros(*a.shape[:-1], len(size)).index_add_(-1, idx, a) / size


def times_sensitivity(att_h, av, sens, variant, B):
    """att_h (32, 8, Na) CPU, av (Na,) all-head attention, sens (512,) benefit per token of each slot"""
    na = att_h.shape[-1]
    if variant == "raw":
        A = chunk_mean(att_h)
    elif variant == "norm":
        x = att_h.float().clone()
        x[..., 0] = 0
        A = chunk_mean(x / x.sum(-1, keepdim=True))
    else:
        A = chunk_mean(av).expand(NL, NKV, -1)
    nc = A.shape[-1]
    score = A[:, None].expand(NL, 2, NKV, nc).reshape(NSLOT, nc).numpy() * np.clip(sens, 0, None)[:, None]
    idx = np.arange(na) // CHUNK
    size = np.bincount(idx[1:])
    order = np.argsort(-score, axis=None, kind="stable")
    cum = np.cumsum(size[order % nc])
    N = B * NSLOT
    full = int(np.searchsorted(cum, N, side="right"))
    sel = np.zeros((NSLOT, nc), dtype=bool)
    sel.reshape(-1)[order[:full]] = True
    m = sel[:, idx]
    m[:, 0] = False
    left = N - (int(cum[full - 1]) if full else 0)
    if left:
        s, c = divmod(int(order[full]), nc)
        m[s, np.flatnonzero(idx == c)[np.flatnonzero(idx == c) > 0][:left]] = True
    return torch.from_numpy(m).view(NL, 2, NKV, na)


def hybrid(fisher, order, B, na):
    """B*256 cells as joint:full would choose them, then B*256 more: positions in the attention order, the slots not
    already upgraded"""
    N = B * NSLOT // 2
    buckets = S.bucket_positions(na)
    F = np.clip(fisher, 0, None) + 1e-12 * fisher.max()
    m = np.zeros((NSLOT, na), dtype=bool)
    left = N
    for i in np.argsort(-F, axis=None, kind="stable"):
        s, b = divmod(int(i), F.shape[1])
        p = buckets[b][:left]
        m[s, p] = True
        left -= len(p)
        if not left:
            break
    o = order.numpy()
    free = np.flatnonzero(~m[:, o].T.reshape(-1))[:N]  # position-major
    m[free % NSLOT, o[free // NSLOT]] = True
    return torch.from_numpy(m).view(NL, 2, NKV, na)


def stats(m, ans_tok, static, dyn):
    total = int(m.sum())
    return dict(cells=total, pos0=int(m[..., 0].sum()), cover=float(m[..., ans_tok].float().mean()),
                k=float(m[:, 0].sum()) / total, ov_static=float((m & static).sum()) / total,
                ov_dyn=float((m & dyn).sum()) / total, head=(m.sum(-1).float() / total).half())
