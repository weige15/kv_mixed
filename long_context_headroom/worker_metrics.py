"""SQuAD answer normalisation (same rule as src/worker.norm, which cannot be imported on CPU without claiming a GPU)."""
import re
import string


def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def contains_answer(text, answer):
    """the normalised answer occurs in the normalised text as whole words"""
    a = norm(answer)
    return bool(a) and f" {a} " in f" {norm(text)} "
