"""Answer-quality metrics. All are computable without a paid judge; see docs/METHODOLOGY.md for definitions and caveats."""
from __future__ import annotations

import re

from backend.textutils import entities, numbers


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.%/\-]", " ", s.lower())).strip()


def keyword_recall(answer: str, keywords: list[str]) -> float:
    """Answer correctness proxy: share of gold key facts (numbers / terms) present in the answer."""
    if not keywords:
        return 0.0
    a = norm(answer)
    return sum(norm(k) in a for k in keywords) / len(keywords)


def context_relevance(passages: list[str], evidence_phrases: list[str], keywords: list[str]) -> float:
    """Mean graded relevance of retrieved passages: 1 if a gold evidence phrase is present, else the share of gold keywords present."""
    if not passages:
        return 0.0
    scores = []
    for p in passages:
        n = norm(p)
        if any(norm(e) in n for e in evidence_phrases):
            scores.append(1.0)
        else:
            scores.append(sum(norm(k) in n for k in keywords) / len(keywords) if keywords else 0.0)
    return sum(scores) / len(scores)


def ungrounded_claim(claim: str, corpus_text: str) -> bool:
    """Strict, retrieval-independent hallucination rule: the claim states a number or a named entity that appears
    nowhere in the uploaded papers."""
    ct = norm(corpus_text)
    missing_n = [n for n in numbers(claim) if n not in ct]
    missing_e = [e for e in entities(claim) if e not in ct]
    return bool(missing_n or missing_e)
