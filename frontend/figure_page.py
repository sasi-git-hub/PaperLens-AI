from pathlib import Path

import streamlit as st

from . import components as C


def render(ctx, sid):
    C.hero("Figure and table analysis", "Browse extracted tables and figures (with PDF page numbers and captions) and ask questions about them.")
    if not C.need_papers(ctx, sid):
        return
    C.llm_banner(ctx)
    papers, sel = C.paper_select(ctx, sid, f"fig_sel_{sid}", "Papers")
    ids = [p.id for p in sel] or None
    vis = ctx.visuals.list_visuals(sid, ids)
    if not vis:
        C.notice("No tables or figures were extracted from the selected papers.", "info")
        return
    st.subheader("Ask about a table or figure")
    opts = {0: "Let PaperLens find the most relevant one"} | {v.id: f"{v.meta.get('label', v.kind)} — {v.title[:34]} (p.{v.page})" for v in vis}
    choice = st.selectbox("Visual", list(opts), format_func=lambda i: opts[i])
    q = st.text_input("Question", "What does Table 1 show?")
    if st.button("Answer", type="primary") and q:
        with st.spinner("Analysing…"):
            a = ctx.visuals.answer(sid, q, ids, choice or None)
        st.markdown(a.answer)
        if a.limitation:
            C.notice(a.limitation, "warn")
        st.caption(f"Method: {a.method}")
        if a.visual:
            st.caption(f"Source: {a.visual.title} — PDF p.{a.visual.page}")
        if a.table_markdown:
            st.markdown(a.table_markdown)
        if a.image_path and Path(a.image_path).exists():
            st.image(a.image_path, width="stretch")
        for c in a.related_text:
            st.markdown(f'<div class="passage">{c.text}<div class="small">Discussed on PDF p.{c.page}</div></div>', unsafe_allow_html=True)
    st.subheader("Extracted visuals")
    t1, t2 = st.tabs([f"Tables ({sum(v.kind == 'table' for v in vis)})", f"Figures ({sum(v.kind == 'figure' for v in vis)})"])
    with t1:
        for v in [v for v in vis if v.kind == "table"]:
            with st.expander(f"{v.meta.get('label')} — {v.title[:40]} (p.{v.page})"):
                st.caption(v.meta.get("caption", ""))
                if v.meta.get("extractor") == "pdfplumber":
                    C.notice("Layout-inferred table: verify cell values against the PDF page.", "warn")
                st.markdown(v.meta.get("markdown") or "_Structure could not be extracted._")
    with t2:
        for v in [v for v in vis if v.kind == "figure"]:
            with st.expander(f"{v.meta.get('label')} — {v.title[:40]} (p.{v.page})"):
                st.caption(v.meta.get("caption", ""))
                if v.meta.get("image_path") and Path(v.meta["image_path"]).exists():
                    st.image(v.meta["image_path"], width="stretch")
                else:
                    st.caption("Image region could not be isolated.")
