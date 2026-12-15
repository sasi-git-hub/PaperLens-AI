"""Okapi BM25 over chunks (Stage 1: keyword retrieval)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from database.models import Chunk
from .textutils import tokenize


def index_text(c: Chunk) -> str:
    return f"{c.section}. {c.text}" if c.kind == "text" else c.text


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokenize(index_text(c))) for c in chunks]
        self.dl = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avgdl = float(self.dl.mean()) if len(chunks) else 1.0
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        # inverted index: term -> [(doc, tf)] for fast scoring
        self.post: dict[str, list[tuple[int, int]]] = {}
        for i, t in enumerate(self.tf):
            for w, f in t.items():
                self.post.setdefault(w, []).append((i, f))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.chunks))
        for w in set(tokenize(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, f in self.post[w]:
                norm = self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                out[i] += idf * f * (self.k1 + 1) / (f + norm)
        return out

    def search(self, query: str, k: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        """Returns [(chunk_index, score)] best-first; only positive scores."""
        s = self.scores(query)
        if allowed is not None:
            mask = np.full(len(s), -1.0); idx = list(allowed); mask[idx] = s[idx]; s = mask
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]

    def query_coverage(self, query: str, indices: list[int]) -> float:
        """IDF-weighted share of query terms present in the given chunks (0..1)."""
        terms = set(tokenize(query))
        if not terms:
            return 0.0
        seen: set[str] = set()
        for i in indices:
            seen |= set(self.tf[i].keys())
        w = {t: self.idf.get(t, math.log(1 + len(self.chunks))) for t in terms}
        return sum(w[t] for t in terms if t in seen) / sum(w.values())
