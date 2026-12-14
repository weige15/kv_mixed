"""CPU only, before any confirmation inference (PLAN.md section 2).  Article construction is src/data.py's build(), copied
here because it is nested in main(); --check rebuilds the old test set and requires equality.  Writes work/confirm.pt and
manifest.csv.  Usage: build_data.py"""
import csv
import glob
import hashlib
import os
import random

import pandas as pd
import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HUB = os.path.expanduser("~/.cache/huggingface/hub")
HEADROOM = os.path.expanduser("~/LM/headroom")
ART_TOKENS = 3600
INSTR = "Read the documents, then answer the question. Reply with only a short phrase copied from the documents."
SEEDS = dict(validation=13, train_unused=14)

tok = AutoTokenizer.from_pretrained(glob.glob(f"{HUB}/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0])
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
seen = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=True)
head, tail = (enc(x) for x in seen.split("@@@"))
head = ([tok.bos_token_id] if head[0] != tok.bos_token_id else []) + head
norm = lambda s: " ".join(s.split())
sha = lambda s: hashlib.sha256(norm(s).encode()).hexdigest()[:16]


def read(split):
    df = pd.read_parquet(glob.glob(f"{HUB}/datasets--rajpurkar--squad/snapshots/*/plain_text/{split}-*.parquet")[0])
    paras, meta = {}, {}  # context -> (title, [(question, answer, char start)]); (context, question) -> (id, all answers)
    for i, t, c, q, a in zip(df.id, df.title, df.context, df.question, df.answers):
        paras.setdefault(c, (t, []))[1].append((q.strip(), str(a["text"][0]), int(a["answer_start"][0])))
        meta.setdefault((c, q.strip()), (i, [str(x) for x in a["text"]]))
    return paras, meta


def build(paras, pool, seed, n=None):
    """src/data.py build(); n=None: as many complete articles as the pool gives"""

    def two_questions(c, rng):
        qs = paras[c][1][:]
        rng.shuffle(qs)
        out = []
        for q, a, at in qs:
            if c[at:at + len(a)] == a and all(a.lower() != b.lower() and q != p for p, b, _ in out):
                out.append((q, a, at))
            if len(out) == 2:
                return out

    rng = random.Random(seed)
    pool = sorted(pool)
    rng.shuffle(pool)
    it, out = iter(pool), []
    while n is None or len(out) < n:
        docs, total = [], 0
        try:
            while total < ART_TOKENS:
                c = next(it)
                docs.append(c)
                total += len(enc(c)) + 6
        except StopIteration:
            assert n is None
            break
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
                               text=(len(pre), len(pre) + len(body)), gold=enc(a), context=docs[p]))
        out.append(dict(ids=ids, n_docs=len(docs), questions=qs, docs=docs))
    return out


def strip(arts):
    return [dict(ids=a["ids"], n_docs=a["n_docs"],
                 questions=[{k: v for k, v in q.items() if k != "context"} for q in a["questions"]]) for a in arts]


def used_by_kv_mixed(paras):
    """paragraphs inside any kv_mixed article set, matched on token ids"""
    keys = {}
    for c, i in zip(paras, tok([" " + c for c in paras], add_special_tokens=False)["input_ids"]):
        keys.setdefault(tuple(i[:12]), []).append((i, c))
    used, slots = set(), 0
    for f in ("work/calib.pt", "work/test.pt", "dynamic_refinement/work/calib_extra.pt"):
        for a in torch.load(os.path.join(ROOT, f), weights_only=False):
            ids, slots = a["ids"], slots + a["n_docs"]
            for j in range(len(ids) - 11):
                for i, c in keys.get(tuple(ids[j:j + 12]), ()):
                    if ids[j:j + len(i)] == i:
                        used.add(c)
    assert len(used) == slots, (len(used), slots)
    return used


def used_by_kv_line(paras):
    """paragraphs that appear in any saved prompt of headroom/kv_sensitivity or headroom/token_kv (text containment)"""
    prompts = []
    for f in ("kv_sensitivity/work/t4k/samples.pt", "kv_sensitivity/work/smoke/samples.pt", "token_kv/work/samples.pt"):
        got = torch.load(os.path.join(HEADROOM, f), weights_only=False)
        for x in (got if isinstance(got, list) else [y for v in got.values() for y in v]):
            if x.get("task", "retrieval") == "retrieval":
                prompts.append(norm(tok.decode(x["ids"])))
    text = "\n".join(prompts)
    return {c for c in paras if norm(c) in text}, len(prompts)


def main():
    train, tmeta = read("train")
    val, vmeta = read("validation")
    titles = sorted({t for t, _ in train.values()})
    random.Random(2026).shuffle(titles)
    calib_titles = set(titles[:len(titles) // 6])

    # the construction code is the old one: it must reproduce the old test set exactly
    old = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    again = strip(build(train, [c for c, (t, _) in train.items() if t not in calib_titles], 12, 512))
    assert again == old, "construction differs from src/data.py"
    print("old test set rebuilt identically")

    mixed = used_by_kv_mixed(train)
    line, n_prompts = used_by_kv_line(train)
    used_norm = {norm(c) for c in mixed | line}
    old_q = {q["q"] for f in ("work/calib.pt", "work/test.pt", "dynamic_refinement/work/calib_extra.pt")
             for a in torch.load(os.path.join(ROOT, f), weights_only=False) for q in a["questions"]}
    train_q = {q for _, qs in train.values() for q, _, _ in qs}
    pools = {}
    pools["validation"] = ({c: (t, [x for x in qs if x[0] not in train_q]) for c, (t, qs) in val.items()}, vmeta)
    pool_t = {c: (t, [x for x in qs if x[0] not in old_q]) for c, (t, qs) in train.items()
              if t not in calib_titles and norm(c) not in used_norm}
    pools["train_unused"] = (pool_t, tmeta)
    print(f"train: kv_mixed used {len(mixed)}, kv_sensitivity/token_kv used {len(line)} ({n_prompts} prompts, "
          f"{len(line - mixed)} not already used); pool {len(pool_t)} paragraphs")

    built = {}
    for src, (paras, meta) in pools.items():
        arts = build(paras, list(paras), SEEDS[src])
        for a in arts:
            a["source"] = src
            for q in a["questions"]:
                c = q["context"]
                q["title"], q["para_sha"] = paras[c][0], sha(c)
                q["qid"], q["golds"] = meta[c, q["q"]]
        built[src] = (arts, paras)
        print(f"{src}: {len(arts)} articles")

    # interleave proportionally, so that any prefix holds both sources in the same ratio
    order = sorted(((i + 0.5) / len(arts), src, i) for src, (arts, _) in built.items() for i in range(len(arts)))
    out = [built[src][0][i] for _, src, i in order]

    # ---- disjointness
    new_docs = [norm(c) for a in out for c in a["docs"]]
    assert len(new_docs) == len(set(new_docs)), "a paragraph is used twice"
    assert not set(new_docs) & used_norm, "old paragraph in the new set"
    qs = [q["q"] for a in out for q in a["questions"]]
    assert not set(qs) & old_q, "old question in the new set"
    print("duplicate question strings inside the new set:", len(qs) - len(set(qs)))
    old_titles = {train[c][0] for c in mixed | line}
    assert not {q["title"] for a in out if a["source"] == "validation" for q in a["questions"]} & old_titles

    with open(os.path.join(HERE, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "source", "question_index", "squad_id", "title", "paragraph_sha", "question", "answer",
                    "n_gold_answers", "article_tokens", "document_shas"])
        for n, a in enumerate(out):
            docs = " ".join(sha(c) for c in a["docs"])
            for i, q in enumerate(a["questions"]):
                w.writerow([n, a["source"], i, q["qid"], q["title"], q["para_sha"], q["q"], q["answer"], len(q["golds"]),
                            len(a["ids"]), docs])
    os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
    for a in out:
        del a["docs"]
        for q in a["questions"]:
            del q["context"]
    torch.save(out, os.path.join(HERE, "work", "confirm.pt"))
    for src in built:
        x = [a for a in out if a["source"] == src]
        na = [len(a["ids"]) for a in x]
        t = [q["title"] for a in x for q in a["questions"][::2]]
        print(f"{src}: articles {len(x)}, tokens {min(na)}-{max(na)} (mean {sum(na) / len(na):.0f}), question titles {len(set(t))}, "
              f"mean docs {sum(a['n_docs'] for a in x) / len(x):.1f}")


if __name__ == "__main__":
    main()
