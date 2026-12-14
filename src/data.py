"""CPU only.  Writes work/calib.pt and work/test.pt (spec.md decision 2).  Usage: python data.py"""
import glob
import os
import random

import pandas as pd
import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.path.dirname(HERE), "work")
HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODEL_PATH = glob.glob(f"{HUB}/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0]
ART_TOKENS, N_CALIB, N_TEST = 3600, 64, 512
INSTR = "Read the documents, then answer the question. Reply with only a short phrase copied from the documents."


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    seen = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=True)
    head, tail = (enc(x) for x in seen.split("@@@"))
    head = ([tok.bos_token_id] if head[0] != tok.bos_token_id else []) + head
    df = pd.read_parquet(glob.glob(f"{HUB}/datasets--rajpurkar--squad/snapshots/*/plain_text/train-*.parquet")[0])
    paras = {}  # context -> (title, [(question, answer, char start)])
    for t, c, q, a in zip(df.title, df.context, df.question, df.answers):
        paras.setdefault(c, (t, []))[1].append((q.strip(), str(a["text"][0]), int(a["answer_start"][0])))
    titles = sorted({t for t, _ in paras.values()})
    random.Random(2026).shuffle(titles)
    calib_titles = set(titles[:len(titles) // 6])

    def two_questions(c, rng):
        qs = paras[c][1][:]
        rng.shuffle(qs)
        out = []
        for q, a, at in qs:
            if c[at:at + len(a)] == a and all(a.lower() != b.lower() and q != p for p, b, _ in out):
                out.append((q, a, at))
            if len(out) == 2:
                return out

    def build(n, pool, seed):
        rng = random.Random(seed)
        pool = sorted(pool)
        rng.shuffle(pool)
        it, out = iter(pool), []
        while len(out) < n:
            docs, total = [], 0
            while total < ART_TOKENS:
                c = next(it)
                docs.append(c)
                total += len(enc(c)) + 6
            rng.shuffle(docs)
            usable = [i for i, c in enumerate(docs) if two_questions(c, random.Random(i))]
            if len(usable) < 2:
                continue
            pa, pb = rng.sample(usable, 2)
            ids = head + enc(INSTR)
            spans, offs = [], []
            for i, c in enumerate(docs):
                pre = enc(f"\n\nDocument {i + 1}:")
                e = tok(" " + c, add_special_tokens=False, return_offsets_mapping=True)
                lo = len(ids)
                ids += pre + e["input_ids"]
                spans.append((lo, len(ids)))
                offs.append((lo + len(pre), e["offset_mapping"]))
            qs = []
            for p in (pa, pb):
                for q, a, at in two_questions(docs[p], rng):
                    start, off = offs[p]
                    ans_tok = [start + j for j, (x, y) in enumerate(off) if y > at + 1 and x < at + 1 + len(a)]
                    assert ans_tok and a.strip() in tok.decode([ids[j] for j in ans_tok])
                    pre = enc("\n\nQuestion:")
                    body = enc(" " + q)
                    qs.append(dict(q=q, answer=a, para=p, span=spans[p], ans_tok=ans_tok, ids=pre + body + tail,
                                   text=(len(pre), len(pre) + len(body)), gold=enc(a)))
            out.append(dict(ids=ids, n_docs=len(docs), questions=qs))
        return out

    os.makedirs(WORK, exist_ok=True)
    used = {}
    for name, n, keep, seed in (("calib", N_CALIB, True, 11), ("test", N_TEST, False, 12)):
        pool = [c for c, (t, _) in paras.items() if (t in calib_titles) == keep]
        got = build(n, pool, seed)
        torch.save(got, os.path.join(WORK, name + ".pt"))
        na = [len(x["ids"]) for x in got]
        lq = [len(q["ids"]) for x in got for q in x["questions"]]
        print(f"{name}: {len(got)} articles, article tokens {min(na)}-{max(na)}, question block {min(lq)}-{max(lq)}, pool {len(pool)}")
        used[name] = {tok.decode(x["ids"][a:b]).split(":", 1)[1] for x in got for q in x["questions"] for a, b in [q["span"]]}
    assert not used["calib"] & used["test"]


if __name__ == "__main__":
    main()
