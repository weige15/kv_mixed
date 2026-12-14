"""Model, KV fake quantiser and the answer pipeline.  Weights = trellis build Bfull; quantiser constants and rotations are
those of ~/LM/headroom/joint_gt.KV (imported, not re-implemented).

Cache layout used here: `art` = per layer (keys, values) of shape (1, 8, Na, 128), keys after RoPE.  A mask is bool
(layers, Na), True = 4 bit.  Question and generated tokens go through hooks: exact (`hi=False`) or all 4 bit (`hi=True`)."""
import os
import sys

import torch

sys.path.insert(0, os.path.expanduser("~/LM/headroom"))
import joint_gt as J  # noqa: E402
from common import load_model  # noqa: E402
from transformers import DynamicCache  # noqa: E402
from transformers.models.llama.modeling_llama import rotate_half  # noqa: E402

BUILD = os.path.expanduser("~/LM/headroom/builds/Bfull/dense.pt")
NL, NKV, HD = 32, 8, 128
EOS = (128001, 128008, 128009)
MAX_NEW = 24
TAIL = 256


class Engine:
    def __init__(self, dev="cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        self.dev = dev
        self.tok, self.model = load_model(device=dev)
        params = dict(self.model.named_parameters())
        payload = torch.load(BUILD, map_location="cpu", weights_only=False, mmap=True)["params"]
        for n, w in payload.items():
            params[n].data.copy_(w.to(dev))
        print(f"loaded {len(payload)} quantised tensors", flush=True)
        base = J.KV(self.model, dev)  # rotations and Lloyd-Max levels of the previous experiments
        for h in base.hooks:
            h.remove()
        self.R, self.levels = base.R, {b: base._levels(b) for b in (2, 4)}
        self.mode, self.capture, self.art_mask, self.start = None, None, None, 0
        self.qcap = None
        for l, L in enumerate(self.model.model.layers):
            for kind, name in (("k", "k_proj"), ("v", "v_proj")):
                getattr(L.self_attn, name).register_forward_hook(lambda m, a, out, l=l, kind=kind: self._hook(l, kind, out))
            L.self_attn.q_proj.register_forward_hook(lambda m, a, out, l=l: self._qhook(l, out))

    # ------------------------------------------------------------------ quantiser
    def quant(self, key, x, bits):
        """x (..., T, NKV*HD) raw projection output -> fake-quantised, same dtype; no BOS handling"""
        lv, mid = self.levels[bits]
        R = self.R[key]
        z = x.float().unflatten(-1, (-1, HD)) @ R
        s = z.square().mean(-1, keepdim=True).sqrt().clamp(min=1e-12)
        return ((lv[torch.bucketize(z / s, mid)] * s) @ R.T).flatten(-2).to(x.dtype)

    def _qhook(self, l, out):
        if self.qcap is not None:
            self.qcap[l, "q"] = out

    def _hook(self, l, kind, out):
        if self.qcap is not None and kind == "k":
            self.qcap[l, "k"] = out
        if self.capture is not None:
            self.capture[l, kind] = out
        if self.art_mask is not None:  # previous run's timing: quantise during the article prefill, per-arm masks
            m = self.art_mask[:, l, self.start:self.start + out.shape[1]]
            q = torch.where(m[:, :, None], self.quant((l, kind), out, 4), self.quant((l, kind), out, 2))
            if self.start == 0:
                q[:, 0] = out[:, 0]
            return q
        if self.mode == "hi":
            return self.quant((l, kind), out, 4)
        return None

    # ------------------------------------------------------------------ article
    def rope(self, pos):
        h = self.model.model.embed_tokens.weight[:1][None]
        cos, sin = self.model.model.rotary_emb(h, position_ids=pos[None])
        return cos[0].float(), sin[0].float()

    def heads(self, x):
        """(T, NKV*HD) -> (1, NKV, T, HD)"""
        return x.view(1, x.shape[-2], NKV, HD).transpose(1, 2)

    def rotate(self, k, cos, sin):
        k = k.float()
        return (k * cos[:, None] + rotate_half(k.view(-1, NKV, HD)) * sin[:, None])

    @torch.no_grad()
    def prefill_article(self, ids):
        """exact prefill; returns dict with the exact, 4-bit and 2-bit cache tensors"""
        ids = torch.tensor(ids, device=self.dev)[None]
        na = ids.shape[1]
        self.capture, self.qcap = {}, {}
        self.model.model(ids, use_cache=False)
        raw, self.capture = self.capture, None
        qraw, self.qcap = self.qcap, None
        cos, sin = self.rope(torch.arange(na, device=self.dev))
        art = {"na": na, "exact": [], 4: [], 2: []}
        for l in range(NL):
            k, v = raw.pop((l, "k"))[0], raw.pop((l, "v"))[0]  # (Na, 1024)
            for name in ("exact", 4, 2):
                if name == "exact":
                    qk, qv = k, v
                else:
                    qk, qv = self.quant((l, "k"), k, name), self.quant((l, "v"), v, name)
                    qk[0], qv[0] = k[0], v[0]  # position 0 (BOS) stays exact
                rk = self.rotate(qk.view(na, NKV, HD), cos, sin).to(k.dtype)
                art[name].append((self.heads(rk.flatten(-2)), self.heads(qv)))
        # the last TAIL article positions as queries, for the previous run's attention rule
        tail = torch.zeros(2, TAIL, na, device=self.dev)
        causal = torch.ones(TAIL, na, dtype=torch.bool, device=self.dev).tril(na - TAIL)
        for l in range(NL):
            tail[l // 16] += self._att(qraw[l, "q"][0, na - TAIL:], art["exact"][l][0][0].float(), na - TAIL, causal)
        art["tail"] = tail
        return art

    def _att(self, q, K, first, causal):
        """q (n, 4096) raw q_proj rows at positions first..; K (8, T, HD) rotated keys -> (n, T) summed over heads"""
        n = len(q)
        cos, sin = self.rope(torch.arange(first, first + n, device=self.dev))
        q = self.rotate(q.view(n * 4, NKV, HD), cos.repeat_interleave(4, 0), sin.repeat_interleave(4, 0)).view(n, 32, HD)
        out = 0
        for g in range(NKV):  # one KV head (4 query heads) at a time keeps the memory small
            sc = q[:, 4 * g:4 * g + 4].reshape(n * 4, HD) @ K[g].T / HD ** 0.5
            sc = sc.view(n, 4, -1).masked_fill(~causal[:, None], float("-inf")).softmax(-1)
            out = out + sc.sum(1)
        return out

    def cache(self, art, masks):
        """masks (B, layers, Na) -> a fresh cache; masks None -> exact cache, batch 1"""
        c = DynamicCache()
        for l in range(NL):
            if masks is None:
                k, v = art["exact"][l]
            else:
                m = masks[:, l, None, :, None]
                k = torch.where(m, art[4][l][0], art[2][l][0])
                v = torch.where(m, art[4][l][1], art[2][l][1])
            c.update(k, v, l)
        return c

    def cache_reprefill(self, ids, masks):
        """previous run's timing: the article is re-run with its own KV quantised"""
        self.art_mask, self.start = masks, 0
        c = DynamicCache()
        self.model.model(torch.tensor(ids, device=self.dev)[None].expand(len(masks), -1), past_key_values=c, use_cache=True)
        self.art_mask = None
        return c

    # ------------------------------------------------------------------ question / answer
    def _run(self, ids, cache):
        return self.model.model(ids, past_key_values=cache, use_cache=True).last_hidden_state

    @torch.no_grad()
    def generate(self, cache, qids, batch, hi):
        self.mode = "hi" if hi else None
        ids = torch.tensor(qids, device=self.dev)[None].expand(batch, -1)
        out, done = [[] for _ in range(batch)], [False] * batch
        for _ in range(MAX_NEW):
            h = self._run(ids, cache)
            nxt = self.model.lm_head(h[:, -1]).argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if not done[b]:
                    if t in EOS:
                        done[b] = True
                    else:
                        out[b].append(t)
                        text = self.tok.decode(out[b])
                        done[b] = "\n" in text.lstrip()
            if all(done):
                break
            ids = nxt[:, None]
        self.mode = None
        return [self.tok.decode(o).strip().split("\n")[0].strip() for o in out]

    @torch.no_grad()
    def forced(self, cache, qids, gold, batch, hi):
        """log-probs (batch, len(gold), vocab) at the positions that predict the gold answer tokens"""
        self.mode = "hi" if hi else None
        ids = torch.tensor(qids + gold[:-1], device=self.dev)[None].expand(batch, -1)
        h = self._run(ids, cache)[:, len(qids) - 1:]
        self.mode = None
        return torch.log_softmax(self.model.lm_head(h).float(), -1)

    @torch.no_grad()
    def attention(self, art, qids):
        """attention mass from every question-block token to every article position, exact cache, summed over heads and over
        layers 0-15 / 16-31 -> (2, Lq, Na)"""
        na, lq = art["na"], len(qids)
        self.qcap = {}
        self._run(torch.tensor(qids, device=self.dev)[None], self.cache(art, None))
        cap, self.qcap = self.qcap, None
        cos, sin = self.rope(torch.arange(na, na + lq, device=self.dev))
        causal = torch.ones(lq, na + lq, dtype=torch.bool, device=self.dev).tril(na)
        out = torch.zeros(2, lq, na, device=self.dev)
        for l in range(NL):
            kq = self.rotate(cap[l, "k"][0].view(lq, NKV, HD), cos, sin)
            K = torch.cat([art["exact"][l][0][0].float(), kq.transpose(0, 1)], 1)  # (8, Na+Lq, HD)
            out[l // 16] += self._att(cap[l, "q"][0], K, na, causal)[:, :na]
        return out
