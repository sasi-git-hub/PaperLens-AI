"""Sentence-Transformers embeddings with an explicit, user-visible fallback."""
from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)
_CACHE: dict[str, "EmbeddingModel"] = {}
_LOCK = threading.Lock()


class EmbeddingModel:
    """Unit-norm embeddings. `backend` is 'sentence-transformers' or 'hashing' (lexical fallback, NOT semantic)."""

    def __init__(self, name: str):
        self.name, self.backend, self.error = name, "sentence-transformers", ""
        try:
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(name)
            self.dim = self._m.get_sentence_embedding_dimension()
        except Exception as e:
            log.warning("embedding model %s unavailable (%s); using hashing fallback", name, e)
            from sklearn.feature_extraction.text import HashingVectorizer
            self.backend, self.error, self.dim = "hashing", str(e)[:200], 1024
            self._m = HashingVectorizer(n_features=self.dim, alternate_sign=False, ngram_range=(1, 2), norm=None)

    @property
    def semantic(self) -> bool:
        return self.backend == "sentence-transformers"

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        if self.semantic:
            v = self._m.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
        else:
            v = self._m.transform(texts).toarray()
        v = np.asarray(v, dtype="float32")
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(n == 0, 1, n)

    def status(self) -> dict:
        return {"model": self.name, "backend": self.backend, "dim": self.dim, "error": self.error}


def get_embedder(name: str) -> EmbeddingModel:
    with _LOCK:
        if name not in _CACHE:
            _CACHE[name] = EmbeddingModel(name)
        return _CACHE[name]
