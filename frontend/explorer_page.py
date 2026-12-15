import pandas as pd
import plotly.express as px
import streamlit as st

from . import components as C


def render(ctx, sid):
    C.hero("Hybrid retrieval explorer", "Inspect each stage — BM25, dense, Reciprocal Rank Fusion and cross-encoder reranking — and tune its parameters.")
    if not C.need_papers(ctx, sid):
        return
    q = st.text_input("Query", "What dataset is used for evaluation?")
    s = ctx.settings
    c1, c2, c3, c4 = st.columns(4)
    bm25_k = c1.slider("BM25 top-k", 5, 100, s.bm25_k)
    dense_k = c2.slider("Dense top-k", 5, 100, s.dense_k)
    rrf_k = c3.slider("RRF constant k", 1, 200, s.rrf_k)
    final_k = c4.slider("Final top-k", 1, 15, s.final_k)
    w1, w2, w3 = st.columns(3)
    wb = w1.slider("BM25 weight", 0.0, 2.0, s.rrf_weight_bm25, 0.1)
    wd = w2.slider("Dense weight", 0.0, 2.0, s.rrf_weight_dense, 0.1)
    rerank = w3.toggle("Cross-encoder rerank", s.use_reranker)
    if not q:
        return
    with st.spinner("Retrieving…"):
        r = ctx.retriever.retrieve(sid, q, mode="hybrid", rerank=rerank, final_k=final_k, bm25_k=bm25_k, dense_k=dense_k,
                                   rrf_k=rrf_k, weights=(wb, wd))
    t = r.timings
    m = st.columns(5)
    for col, (k, lab) in zip(m, [("bm25_ms", "BM25"), ("dense_ms", "Dense"), ("fusion_ms", "Fusion"), ("rerank_ms", "Rerank"), ("total_ms", "Total")]):
        col.metric(lab, f"{t[k]:.1f} ms")
    st.caption(f"Query coverage by the final passages: {r.coverage:.2f}")

    def table(hits, key):
        return pd.DataFrame([{"rank": i, "paper": h.chunk.title[:38], "page": h.chunk.page, "kind": h.chunk.kind,
                              "section": h.chunk.section[:24], key: round(h.scores.get(key, 0), 4),
                              "preview": h.chunk.text[:110].replace("\n", " ")} for i, h in enumerate(hits[:10], 1)])

    tabs = st.tabs(["BM25", "Dense", "RRF fusion", "Reranked (final)"])
    for tab, stage, key in zip(tabs, ["bm25", "dense", "rrf", "rerank"], ["bm25", "dense", "rrf", "rerank"]):
        with tab:
            if stage in r.stages:
                st.dataframe(table(r.stages[stage], key), width="stretch", hide_index=True)
            else:
                st.caption("Stage not run (disabled).")
    rows = []
    for h in (r.stages.get("rerank") or r.stages.get("rrf", []))[:12]:
        lab = f"{h.chunk.title[:18]} p.{h.chunk.page}"
        for st_name in ("bm25", "dense", "rrf", "rerank"):
            if st_name in h.ranks:
                rows.append({"passage": lab + f" #{h.chunk.id}", "stage": st_name, "rank": h.ranks[st_name]})
    if rows:
        fig = px.line(pd.DataFrame(rows), x="stage", y="rank", color="passage", markers=True, category_orders={"stage": ["bm25", "dense", "rrf", "rerank"]})
        fig.update_yaxes(autorange="reversed", title="rank (1 = best)")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.subheader("How passages move between stages")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Final evidence")
    for i, h in enumerate(r.hits, 1):
        with st.expander(f"{i}. {h.chunk.title[:60]} — p.{h.chunk.page} · {h.chunk.section}"):
            st.write(h.chunk.text)
            st.caption(" · ".join(f"{k}: {v:.4f}" for k, v in h.scores.items()))
