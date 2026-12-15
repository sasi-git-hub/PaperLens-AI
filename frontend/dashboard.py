import pandas as pd
import plotly.express as px
import streamlit as st

from . import components as C
from backend.pdf_processor import ocr_available


def render(ctx, sid):
    C.hero("Research dashboard", "Hybrid retrieval, claim-level verification and page-accurate citations for your paper collection.")
    s = ctx.db.stats(sid)
    cols = st.columns(5)
    C.kpi(cols[0], s["papers"], "Papers uploaded")
    C.kpi(cols[1], s["questions"], "Questions asked")
    C.kpi(cols[2], s["chunks"], "Indexed passages")
    C.kpi(cols[3], s["pages"], "Pages processed")
    C.kpi(cols[4], f"{s['avg_faithfulness']:.0%}" if s["questions"] - s["abstained"] > 0 else "–", "Avg. answer faithfulness")
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Retrieval & response performance")
        hist = ctx.db.qa_history(sid, 100)
        if hist:
            df = pd.DataFrame(hist[::-1]).reset_index(drop=True)
            df["#"] = df.index + 1
            fig = px.bar(df, x="#", y=["retrieval_ms", "total_ms"], barmode="group",
                         labels={"value": "milliseconds", "variable": ""}, color_discrete_sequence=["#5b6ee1", "#c7cdfa"])
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch")
            c1, c2, c3 = st.columns(3)
            c1.metric("Avg retrieval", f"{s['avg_retrieval_ms']:.0f} ms")
            c2.metric("Avg total", f"{s['avg_total_ms'] / 1000:.1f} s")
            c3.metric("Abstentions", s["abstained"])
        else:
            C.notice("No questions asked yet — head to **Research Paper Chat**.", "info")
        st.subheader("Recent activity")
        act = ctx.db.recent_activity(sid, 8)
        if act:
            for a in act:
                st.markdown(f"<div class='small'>{a['created_at'].replace('T', ' ')} · <b>{a['kind']}</b> · {a['detail']}</div>", unsafe_allow_html=True)
        else:
            st.caption("Nothing yet.")
    with right:
        st.subheader("System status")
        prov, note = ctx.generator.resolve()
        emb, rer = ctx.retriever.embedder, ctx.retriever.reranker
        ocr_ok, ocr_why = ocr_available()
        ver = ctx.verifier.status()
        from backend.vector_retriever import faiss as _faiss
        rows = [("Dense embeddings", emb.backend, emb.semantic), ("Vector search", "FAISS" if _faiss is not None else "numpy exact", True), ("Cross-encoder reranker", rer.backend, rer.neural),
                ("Claim verifier", ver["method"].split(" +")[0], ver["model"] != "-"), ("LLM provider", prov.name, prov.strong),
                ("OCR (scanned PDFs)", "Tesseract" if ocr_ok else "unavailable", ocr_ok)]
        for k, v, ok in rows:
            st.markdown(f"<div class='card' style='padding:.55rem .9rem;margin-bottom:.4rem'><b>{k}</b><br>"
                        f"{C.badge(v, 'ok' if ok else 'warn')}</div>", unsafe_allow_html=True)
        if not ocr_ok:
            st.caption(f"OCR: {ocr_why}.")
        if note:
            C.notice(note, "warn")
