"""CPU only, before any GPU work (PLAN.md section 3).  16K "controlled long-context retrieval" versions of the first
64 articles of early_attention/dev128.json: same questions, answers and evidence paragraphs, plus unrelated SQuAD
paragraphs.  Writes work/long16k.pt, results/data_manifest.csv, results/data_check.json.  Never opens calibration
articles' documents or the sealed confirmation set."""
import csv
import hashlib
import json
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "independent_confirmation"), os.path.join(ROOT, "src")]
sys.dont_write_bytecode = True

import build_data as BD  # noqa: E402  (module level only loads the tokenizer; its main() is not run)
from worker_metrics import contains_answer  # noqa: E402

N, TARGET, SEED = 64, 16000, 20261215
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))  # quarters of the two evidence paragraphs, cycled over articles
enc, tok = BD.enc, BD.tok


def doc_ids(i, c):
    """(marker ids, paragraph ids, offset mapping) of document i (0-based) exactly as build() writes it"""
    e = tok(" " + c, add_special_tokens=False, return_offsets_mapping=True)
    return enc(f"\n\nDocument {i + 1}:"), e["input_ids"], e["offset_mapping"]


def main():
    train, meta = BD.read("train")
    titles = sorted({t for t, _ in train.values()})
    random.Random(2026).shuffle(titles)
    calib_titles = set(titles[:len(titles) // 6])
    old = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    arts = BD.build(train, [c for c, (t, _) in train.items() if t not in calib_titles], 12, 512)
    assert BD.strip(arts) == old, "rebuilt test set differs from work/test.pt"
    dev = json.load(open(os.path.join(ROOT, "early_attention", "dev128.json")))
    selected = dev[:N]
    pool = [c for i, a in enumerate(arts) if i not in set(dev) for c in a["docs"]]  # documents of the other 384 articles
    assert len(pool) == len(set(pool))
    head = old[0]["ids"][:len(BD.head) + len(enc(BD.INSTR))]
    assert head == BD.head + enc(BD.INSTR)
    length = {}
    n_tokens = lambda c: length.setdefault(c, len(doc_ids(0, c)[1]) + len(doc_ids(0, c)[0]))

    out, rows, checks = [], [], dict(rebuilt_test_identical=True, articles=N, pool_paragraphs=len(pool))
    for k, index in enumerate(selected):
        a, rng = arts[index], random.Random(SEED + index)
        ev = sorted({q["para"] for q in a["questions"]})
        assert len(ev) == 2
        ev_docs = [a["docs"][p] for p in ev]
        ev_titles = {train[c][0] for c in ev_docs}
        answers = [g for q in a["questions"] for g in meta[q["context"], q["q"]][1]]
        others = [c for i, c in enumerate(a["docs"]) if i not in ev]
        total = sum(map(n_tokens, a["docs"]))
        order = pool[:]
        rng.shuffle(order)
        added, rejected = [], dict(same_title=0, answer_text=0)
        for c in order:
            if total >= TARGET - len(head):
                break
            if train[c][0] in ev_titles:
                rejected["same_title"] += 1
                continue
            if any(contains_answer(c, g) for g in answers):
                rejected["answer_text"] += 1
                continue
            added.append(c)
            total += n_tokens(c)
        fill = others + added
        rng.shuffle(fill)
        # insert the two evidence paragraphs so that their centres hit the target relative positions
        bins = PAIRS[k % len(PAIRS)]
        targets = [(b + rng.uniform(.1, .9)) / 4 for b in bins]
        first = k // len(PAIRS) % 2 if k % 2 == 0 else 1 - k // len(PAIRS) % 2  # which paragraph comes first
        evs = [ev_docs[first], ev_docs[1 - first]]
        cum = [0]
        for c in fill:
            cum.append(cum[-1] + n_tokens(c))
        cuts, before = [], 0
        for e_doc, t in zip(evs, targets):
            centre = lambda j: cum[j] + before + n_tokens(e_doc) / 2
            j = min(range(cuts[-1] if cuts else 0, len(cum)), key=lambda j: abs(centre(j) - t * total))
            cuts.append(j)
            before += n_tokens(e_doc)
        docs = fill[:cuts[0]] + [evs[0]] + fill[cuts[0]:cuts[1]] + [evs[1]] + fill[cuts[1]:]
        assert len(docs) == len(set(docs)) == len(a["docs"]) + len(added)
        ids, spans, offs = head[:], {}, {}
        for i, c in enumerate(docs):
            pre, body, off = doc_ids(i, c)
            lo = len(ids)
            ids += pre + body
            spans[c] = (lo, len(ids))
            offs[c] = (lo + len(pre), off)
        qs = []
        for q in a["questions"]:
            c = q["context"]
            at = next(at for qq, ans, at in train[c][1] if qq == q["q"] and ans == q["answer"])
            start, off = offs[c]
            ans_tok = [start + j for j, (x, y) in enumerate(off) if y > at + 1 and x < at + 1 + len(q["answer"])]
            assert ans_tok and q["answer"].strip() in tok.decode([ids[j] for j in ans_tok])
            assert [ids[j] for j in ans_tok] == [a["ids"][j] for j in q["ans_tok"]]  # same answer tokens as at 4K
            marker = len(doc_ids(docs.index(c), c)[0])
            old_marker = len(doc_ids(q["para"], c)[0])
            assert ids[spans[c][0] + marker:spans[c][1]] == a["ids"][q["span"][0] + old_marker:q["span"][1]]
            qs.append(dict({n: q[n] for n in ("q", "answer", "ids", "text", "gold")}, span=spans[c], ans_tok=ans_tok,
                           para=docs.index(c)))
        # no document other than the 4K ones may contain an answer
        assert not any(contains_answer(c, g) for c in added for g in answers)
        out.append(dict(index=index, ids=ids, n_docs=len(docs), questions=qs))
        for qi, (q, q4) in enumerate(zip(qs, a["questions"])):
            rows.append(dict(order=k, article=index, question=qi, na_4k=len(a["ids"]), na_16k=len(ids),
                             docs_4k=len(a["docs"]), docs_16k=len(docs), distractors=len(added),
                             rejected_same_title=rejected["same_title"], rejected_answer_text=rejected["answer_text"],
                             answer_rel_pos_4k=round(q4["ans_tok"][0] / len(a["ids"]), 4),
                             answer_rel_pos_16k=round(q["ans_tok"][0] / len(ids), 4),
                             answer_quarter_16k=min(3, int(4 * q["ans_tok"][0] / len(ids))),
                             other_4k_docs_with_answer=sum(contains_answer(c, q["answer"]) for c in others),
                             distractor_shas=hashlib.sha256(" ".join(added).encode()).hexdigest()[:16]))

    na = [len(x["ids"]) for x in out]
    checks.update(na_min=min(na), na_max=max(na), na_mean=sum(na) / len(na),
                  answer_quarter_counts={str(n): [sum(r["answer_quarter_16k"] == b for r in rows if r["order"] < n)
                                                  for b in range(4)] for n in (32, 64)},
                  distractors_mean=sum(r["distractors"] for r in rows) / len(rows),
                  questions_with_answer_in_other_4k_docs=sum(r["other_4k_docs_with_answer"] > 0 for r in rows),
                  distractors_with_answer_text=0)
    torch.save(out, os.path.join(HERE, "work", "long16k.pt"))
    with open(os.path.join(HERE, "results", "data_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    checks["long16k_sha256"] = hashlib.sha256(open(os.path.join(HERE, "work", "long16k.pt"), "rb").read()).hexdigest()
    json.dump(checks, open(os.path.join(HERE, "results", "data_check.json"), "w"), indent=1)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
