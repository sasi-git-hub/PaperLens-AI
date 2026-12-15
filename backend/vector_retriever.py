"""Dense retrieval (Stage 2): persisted per-session embedding store with FAISS (cosine via inner product)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from config import VECTOR_DIR
from database.models import Chunk
from .bm25_retriever import index_text
from .embeddings import EmbeddingModel

log = logging.getLogger(__name__)
import os

# FAISS is opt-in (PAPERLENS_USE_FAISS=1). On macOS its bundled OpenMP runtime collides with PyTorch's ("OMP: Error #15",
# hard crash once the local LLM generates), and exact numpy search returns identical results at paper-collection scale.
faiss = None
if os.getenv("PAPERLENS_USE_FAISS", "0") == "1":
    try:
        import faiss
    except Exception:
        faiss = None


class VectorStore:
    """Embeddings are cached on disk keyed by chunk id, so re-opening or adding a paper never re-embeds old chunks."""

    def __init__(self, session_id: str, embedder: EmbeddingModel, root: Path = VECTOR_DIR):
        self.dir = Path(root) / session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.ids: list[int] = []
        self.matrix = np.zeros((0, embedder.dim), dtype="float32")
        self.index = None
        self.last_index_seconds = 0.0
        self.last_new_chunks = 0
        self._load()

    @property
    def search_backend(self) -> str:
        return "faiss (IndexFlatIP)" if faiss is not None else "numpy exact cosine"

    @property
    def _tag(self) -> str:
        return self.embedder.name.replace("/", "_") + "_" + self.embedder.backend

    def _load(self) -> None:
        f = self.dir / f"{self._tag}.npz"
        if f.exists():
            try:
                z = np.load(f)
                self.ids, self.matrix = [int(i) for i in z["ids"]], z["emb"].astype("float32")
            except Exception as e:
                log.warning("vector store unreadable (%s); will rebuild", e)

    def _save(self) -> None:
        np.savez(self.dir / f"{self._tag}.npz", ids=np.array(self.ids), emb=self.matrix)
        (self.dir / "meta.json").write_text(json.dumps({**self.embedder.status(), "n": len(self.ids)}))

    def sync(self, chunks: list[Chunk]) -> int:
        """Bring the store in line with the DB chunks. Returns number of newly embedded chunks."""
        want = {c.id: c for c in chunks}
        have = {i: r for i, r in zip(self.ids, range(len(self.ids)))}
        new = [i for i in want if i not in have]
        stale = [i for i in have if i not in want]
        if not new and not stale and self.index is not None:
            return 0
        t0 = time.time()
        keep = [i for i in self.ids if i in want]
        mat = self.matrix[[have[i] for i in keep]] if keep else np.zeros((0, self.embedder.dim), "float32")
        if new:
            emb = self.embedder.encode([index_text(want[i]) for i in new])
            mat = np.vstack([mat, emb]) if len(mat) else emb
        self.ids, self.matrix = keep + new, mat
        self.index = None
        if new or stale:
            self._save()
        self._build_index()
        self.last_index_seconds, self.last_new_chunks = time.time() - t0, len(new)
        return len(new)

    def _build_index(self) -> None:
        if faiss is not None and len(self.ids):
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)
        else:
            self.index = object()      # marker: built

    def search(self, qvec: np.ndarray, k: int, allowed_ids: set[int] | None = None) -> list[tuple[int, float]]:
        """Returns [(chunk_id, cosine)] best-first."""
        if not self.ids:
            return []
        if allowed_ids is None and faiss is not None and hasattr(self.index, "search"):
            sims, idx = self.index.search(qvec.reshape(1, -1).astype("float32"), min(k, len(self.ids)))
            return [(self.ids[i], float(s)) for i, s in zip(idx[0], sims[0]) if i >= 0]
        sims = self.matrix @ qvec
        if allowed_ids is not None:
            sims = np.where([i in allowed_ids for i in self.ids], sims, -np.inf)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(self.ids[i], float(sims[i])) for i in order if np.isfinite(sims[i])]
