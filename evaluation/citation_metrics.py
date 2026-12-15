"""Citation accuracy: does a cited passage really contain gold evidence for the question?"""
from __future__ import annotations

from .answer_metrics import norm


def passage_is_gold(chunk_text: str, chunk_paper_key: str, chunk_page: int, entry: dict) -> bool:
    if chunk_paper_key != entry["paper"]:
        return False
    n = norm(chunk_text)
    return any(norm(p) in n for p in entry.get("evidence_phrases", []))


def citation_accuracy(cited: list[tuple[str, str, int]], entry: dict) -> tuple[int, int]:
    """cited = [(passage_text, paper_key, page)]. Returns (n_correct, n_total)."""
    ok = sum(passage_is_gold(t, k, p, entry) for t, k, p in cited)
    return ok, len(cited)
