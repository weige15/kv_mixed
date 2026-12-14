"""Diagnosis of the failed pilot check 3 (joint vs split prefill).  First-token log-probs of one joint forward against
(a) the split path used here (evaluator's article cache) and (b) a split forward on HF's own cache.  No quantised arm is
run.  32 questions of the 8 pilot articles -> results/diag_prefill.json.  Start with CUDA_VISIBLE_DEVICES and MY_UUID."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src")]
sys.dont_write_bytecode = True

import torch  # noqa: E402

import worker as W  # noqa: E402  (claims the GPU before loading anything)
import engine as E  # noqa: E402
from transformers import DynamicCache  # noqa: E402


def main():
    torch.set_grad_enabled(False)
    data = torch.load(os.path.join(ROOT, "work", "test.pt"), weights_only=False)
    dev = json.load(open(os.path.join(ROOT, "early_attention", "dev128.json")))
    e = E.Engine()
    T = lambda ids: torch.tensor(ids, device=e.dev)[None]
    logp = lambda h: torch.log_softmax(e.model.lm_head(h[:, -1]).float(), -1)[0]
    rows = []
    for i in dev[:8]:
        W.check_gpu()
        a = data[i]
        art = e.prefill_article(a["ids"])
        native = DynamicCache()
        e._run(T(a["ids"]), native)
        for q in a["questions"]:
            joint = logp(e._run(T(a["ids"] + q["ids"]), DynamicCache()))
            mine = logp(e._run(T(q["ids"]), e.cache(art, None)))
            hf = logp(e._run(T(q["ids"]), W.clone(native)))
            row = dict(article=i)
            for name, x in (("evaluator_cache", mine), ("hf_cache", hf)):
                top = joint.topk(5).indices
                row[name] = dict(argmax_same=bool(joint.argmax() == x.argmax()),
                                 top1_dlogp=float((x[top[0]] - joint[top[0]]).abs()),
                                 top5_max_dlogp=float((x[top] - joint[top]).abs().max()),
                                 kl_joint_split=float((joint.exp() * (joint - x)).sum()),
                                 total_variation=float((joint.exp() - x.exp()).abs().sum() / 2))
            rows.append(row)
    out = dict(n=len(rows), rows=rows)
    for name in ("evaluator_cache", "hf_cache"):
        v = [r[name] for r in rows]
        out[name] = dict(argmax_differ=sum(not x["argmax_same"] for x in v),
                         **{k: dict(mean=sum(x[k] for x in v) / len(v), max=max(x[k] for x in v))
                            for k in ("top1_dlogp", "top5_max_dlogp", "kl_joint_split", "total_variation")})
    json.dump(out, open(os.path.join(HERE, "results", "diag_prefill.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
