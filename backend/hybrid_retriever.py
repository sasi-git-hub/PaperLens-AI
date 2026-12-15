"""Hybrid retrieval pipeline: BM25 + dense -> weighted Reciprocal Rank Fusion -> Cross-Encoder rerank."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from config import Settings
from database.db_manager import Database
from database.models import Chunk
from .bm25_retriever import BM25Retriever, index_text
from .embeddings import EmbeddingModel, get_embedder
from .reranker import Reranker, get_reranker
from .vector_retriever import VectorStore

log = logging.getLogger(__name__)
EXCLUDED_SECTIONS = ("references", "acknowledgements", "acknowledgments", "bibliography")


@dataclass
class Hit:
    chunk: Chunk
    scores: dict = field(default_factory=dict)      # bm25, dense, rrf, rerank (whichever stages ran)
    ranks: dict = field(default_factory=dict)       # 1-based rank in each stage
    score: float = 0.0                              # final ordering score


@dataclass
class RetrievalResult:
    query: str
    mode: str
    hits: list[Hit]
    stages: dict[str, list[Hit]]                    # per-stage candidate lists, for the explorer
    timings: dict
    coverage: float
    reranked: bool
    params: dict


class HybridRetriever:
    def __init__(self, db: Database, settings: Settings, embedder: EmbeddingModel | None = None, reranker: Reranker | None = None):
        self.db, self.settings = db, settings
        self.embedder = embedder or get_embedder(settings.embedding_model)
        self._reranker = reranker
        self._state: dict[str, dict] = {}

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = get_reranker(self.settings.reranker_model)
        return self._reranker

    # ---------------- indexing
    def ensure_index(self, sid: str) -> dict:
        chunks = self.db.get_chunks(sid)
        sig = (len(chunks), max((c.id for c in chunks), default=0))
        st = self._state.get(sid)
        if st and st["sig"] == sig:
            return {"new_chunks": 0, "seconds": 0.0, "n_chunks": len(chunks)}
        t0 = time.time()
        store = st["store"] if st else VectorStore(sid, self.embedder)
        new = store.sync(chunks)
        self._state[sid] = dict(sig=sig, chunks=chunks, by_id={c.id: c for c in chunks},
                                pos={c.id: i for i, c in enumerate(chunks)}, bm25=BM25Retriever(chunks), store=store)
        return {"new_chunks": new, "seconds": time.time() - t0, "n_chunks": len(chunks)}

    def invalidate(self, sid: str) -> None:
        self._state.pop(sid, None)

    # ---------------- retrieval
    def retrieve(self, sid: str, query: str, paper_ids: list[int] | None = None, mode: str = "hybrid",
                 rerank: bool | None = None, final_k: int | None = None, bm25_k: int | None = None,
                 dense_k: int | None = None, rrf_k: int | None = None, kinds: tuple[str, ...] | None = None,
                 weights: tuple[float, float] | None = None, include_references: bool = False,
                 sections: tuple[str, ...] | None = None) -> RetrievalResult:
        assert mode in ("bm25", "dense", "hybrid")
        s = self.settings
        final_k, bm25_k, dense_k = final_k or s.final_k, bm25_k or s.bm25_k, dense_k or s.dense_k
        rrf_k = rrf_k or s.rrf_k
        w_b, w_d = weights or (s.rrf_weight_bm25, s.rrf_weight_dense)
        rerank = s.use_reranker if rerank is None else rerank
        self.ensure_index(sid)
        st = self._state[sid]
        t_all = time.perf_counter()
        allowed_pos = {i for i, c in enumerate(st["chunks"])
                       if (paper_ids is None or c.paper_id in paper_ids)
                       and (kinds is None or c.kind in kinds)
                       and (sections is None or any(k in c.section.lower() for k in sections))
                       and (include_references or c.section.lower().strip(" .0123456789") not in EXCLUDED_SECTIONS)}
        timings = {"bm25_ms": 0.0, "dense_ms": 0.0, "fusion_ms": 0.0, "rerank_ms": 0.0}
        stages: dict[str, list[Hit]] = {}
        cand: dict[int, Hit] = {}

        def get(cid: int) -> Hit:
            if cid not in cand:
                cand[cid] = Hit(st["by_id"][cid])
            return cand[cid]

        if not allowed_pos:
            return RetrievalResult(query, mode, [], {}, {**timings, "total_ms": 0.0}, 0.0, False, {})
        if mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            res = st["bm25"].search(query, bm25_k, allowed_pos)
            timings["bm25_ms"] = (time.perf_counter() - t) * 1000
            stages["bm25"] = []
            for r, (pos, sc) in enumerate(res, 1):
                h = get(st["chunks"][pos].id); h.scores["bm25"], h.ranks["bm25"] = sc, r
                stages["bm25"].append(h)
        if mode in ("dense", "hybrid"):
            t = time.perf_counter()
            qv = self.embedder.encode([query])[0]
            allowed_ids = {st["chunks"][i].id for i in allowed_pos}
            res = st["store"].search(qv, dense_k, allowed_ids)
            timings["dense_ms"] = (time.perf_counter() - t) * 1000
            stages["dense"] = []
            for r, (cid, sc) in enumerate(res, 1):
                h = get(cid); h.scores["dense"], h.ranks["dense"] = sc, r
                stages["dense"].append(h)

        t = time.perf_counter()
        if mode == "hybrid":
            for h in cand.values():
                h.scores["rrf"] = (w_b / (rrf_k + h.ranks["bm25"]) if "bm25" in h.ranks else 0.0) + \
                                  (w_d / (rrf_k + h.ranks["dense"]) if "dense" in h.ranks else 0.0)
                h.score = h.scores["rrf"]
            ordered = sorted(cand.values(), key=lambda h: -h.score)
            stages["rrf"] = ordered
        else:
            key = "bm25" if mode == "bm25" else "dense"
            for h in cand.values():
                h.score = h.scores.get(key, 0.0)
            ordered = sorted(cand.values(), key=lambda h: -h.score)
        timings["fusion_ms"] = (time.perf_counter() - t) * 1000

        did_rerank = False
        if rerank and ordered:
            t = time.perf_counter()
            pool = ordered[: max(final_k * 3, 15)]
            for h, sc in zip(pool, self.reranker.score(query, [index_text(h.chunk) for h in pool])):
                h.scores["rerank"] = sc
            pool.sort(key=lambda h: -h.scores["rerank"])
            for r, h in enumerate(pool, 1):
                h.ranks["rerank"], h.score = r, h.scores["rerank"]
            stages["rerank"] = pool
            ordered, did_rerank = pool, True
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000
        hits = ordered[:final_k]
        cov = st["bm25"].query_coverage(query, [st["pos"][h.chunk.id] for h in hits])
        timings["total_ms"] = (time.perf_counter() - t_all) * 1000
        return RetrievalResult(query, mode, hits, stages, timings, cov, did_rerank,
                               dict(final_k=final_k, bm25_k=bm25_k, dense_k=dense_k, rrf_k=rrf_k, weights=(w_b, w_d)))
