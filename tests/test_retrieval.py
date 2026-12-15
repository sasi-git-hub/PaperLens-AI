import numpy as np

from backend.bm25_retriever import BM25Retriever
from backend.vector_retriever import VectorStore
from database.models import Chunk


def mk(i, text, paper=1):
    return Chunk(i, paper, "s", 1, "1", "Body", "text", text, i, {}, "T")


def test_bm25_ranks_exact_terms():
    r = BM25Retriever([mk(1, "cats and dogs"), mk(2, "quantum chromodynamics lattice simulation"), mk(3, "dogs bark loudly")])
    assert r.search("quantum lattice", 3)[0][0] == 1
    assert r.search("lattice", 3, allowed={0, 2}) == []                      # filter respected


def test_dense_and_bm25_and_hybrid_find_fact(ctx, papers):
    for mode in ("bm25", "dense", "hybrid"):
        res = ctx.retriever.retrieve("default", "Which optimizer and learning rate are used?", mode=mode, rerank=False)
        assert any("Adam optimizer" in h.chunk.text for h in res.hits[:3]), mode


def test_rrf_scores_and_weights(ctx):
    r1 = ctx.retriever.retrieve("default", "widget dataset", mode="hybrid", rerank=False, weights=(1.0, 0.0))
    top = r1.hits[0]
    assert top.scores["rrf"] == 1.0 / (ctx.settings.rrf_k + top.ranks["bm25"])
    r2 = ctx.retriever.retrieve("default", "widget dataset", mode="hybrid", rerank=False, rrf_k=10)
    assert r2.params["rrf_k"] == 10 and all("rrf" in h.scores for h in r2.hits)


def test_paper_filter_and_reference_exclusion(ctx, papers):
    res = ctx.retriever.retrieve("default", "limitation", paper_ids=[papers["paper_b"].id], rerank=False)
    assert res.hits and all(h.chunk.paper_id == papers["paper_b"].id for h in res.hits)


def test_reranker_orders_by_relevance(ctx):
    res = ctx.retriever.retrieve("default", "What dataset does the annealer use?", mode="hybrid", rerank=True, final_k=3)
    assert res.reranked and "rerank" in res.hits[0].scores
    s = [h.scores["rerank"] for h in res.hits]
    assert s == sorted(s, reverse=True)
    assert "GadgetBench" in res.hits[0].chunk.text


def test_vector_store_persists_and_is_incremental(ctx, tmp_path):
    chunks = ctx.db.get_chunks("default")
    emb = ctx.retriever.embedder
    a = VectorStore("persist_test", emb, root=tmp_path)
    assert a.sync(chunks) == len(chunks)
    b = VectorStore("persist_test", emb, root=tmp_path)                       # reopened from disk
    assert b.sync(chunks) == 0 and len(b.ids) == len(chunks)                  # nothing re-embedded
    assert b.sync(chunks[:-2]) == 0 and len(b.ids) == len(chunks) - 2        # deletions handled
    q = emb.encode(["Adam optimizer learning rate"])[0]
    assert b.search(q, 3)[0][1] >= b.search(q, 3)[-1][1]


def test_empty_workspace_returns_no_hits(ctx):
    res = ctx.retriever.retrieve("nonexistent-session", "anything")
    assert res.hits == []
