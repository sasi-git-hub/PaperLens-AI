"""Cross-Encoder reranking (Stage 4) with a disclosed lexical fallback."""
from __future__ import annotations

import logging
import math
import threading

from .textutils import tokenize

log = logging.getLogger(__name__)
_CACHE: dict[str, "Reranker"] = {}
_LOCK = threading.Lock()


class Reranker:
    def __init__(self, name: str):
        self.name, self.backend, self.error = name, "cross-encoder", ""
        try:
            from sentence_transformers import CrossEncoder
            self._m = CrossEncoder(name)
        except Exception as e:
            log.warning("cross-encoder %s unavailable (%s); using lexical fallback", name, e)
            self.backend, self.error, self._m = "lexical-fallback", str(e)[:200], None

    @property
    def neural(self) -> bool:
        return self._m is not None

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance in (0,1)."""
        if not passages:
            return []
        if self._m is not None:
            raw = self._m.predict([(query, p) for p in passages], show_progress_bar=False)
            return [1 / (1 + math.exp(-float(x))) for x in raw]
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / max(len(q), 1) for p in passages]

    def status(self) -> dict:
        return {"model": self.name, "backend": self.backend, "error": self.error}


def get_reranker(name: str) -> Reranker:
    with _LOCK:
        if name not in _CACHE:
            _CACHE[name] = Reranker(name)
        return _CACHE[name]
