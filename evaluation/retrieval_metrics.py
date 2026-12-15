"""Rank-based retrieval metrics over binary relevance lists (1 = relevant retrieved passage)."""
from __future__ import annotations

import math


def precision_at_k(rels: list[int], k: int) -> float:
    top = rels[:k]
    return sum(top) / k if k else 0.0


def recall_at_k(rels: list[int], k: int, total_relevant: int) -> float:
    return sum(rels[:k]) / total_relevant if total_relevant else 0.0


def reciprocal_rank(rels: list[int]) -> float:
    return next((1 / (i + 1) for i, r in enumerate(rels) if r), 0.0)


def ndcg_at_k(rels: list[int], k: int, total_relevant: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(total_relevant, k)))
    return dcg / idcg if idcg else 0.0


def all_metrics(rels: list[int], k: int, total_relevant: int) -> dict:
    return {"precision": precision_at_k(rels, k), "recall": recall_at_k(rels, k, total_relevant),
            "mrr": reciprocal_rank(rels), "ndcg": ndcg_at_k(rels, k, total_relevant),
            "hit": float(any(rels[:k]))}
