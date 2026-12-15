import time

import streamlit as st

from . import components as C


def render(ctx, sid):
    C.hero("Upload research papers", "PDFs are validated, parsed with true page numbers, split into sections, and indexed. Duplicates are detected automatically.")
    files = st.file_uploader("Drop one or more PDF files", type=["pdf"], accept_multiple_files=True)
    if files and st.button(f"Process {len(files)} file(s)", type="primary"):
        bar, rows = st.progress(0.0), []
        for i, f in enumerate(files):
            with st.spinner(f"Parsing and indexing {f.name}…"):
                r = ctx.ingestor.ingest(sid, f.name, f.getvalue())
            rows.append(r)
            bar.progress((i + 1) / len(files))
        with st.spinner("Building embeddings…"):
            t = time.time()
            ctx.retriever.invalidate(sid)
            info = ctx.retriever.ensure_index(sid)
        for r in rows:
            if r.status == "added":
                st.success(f"✅ **{r.paper.title}** — {r.message} ({r.seconds:.1f}s)")
            elif r.status == "duplicate":
                st.info(f"♻️ **{r.filename}** — duplicate. {r.message}")
            else:
                st.error(f"❌ **{r.filename}** — {r.message}")
            for w in r.warnings or []:
                C.notice(w, "warn")
        if info["new_chunks"]:
            st.caption(f"Embedded {info['new_chunks']} new passages in {time.time() - t:.1f}s.")
    papers = ctx.db.list_papers(sid)
    if papers:
        st.subheader(f"Currently in this workspace ({len(papers)})")
        st.dataframe([{"Title": p.title, "Pages": p.n_pages, "Tables": p.n_tables, "Figures": p.n_figures,
                       "OCR pages": p.ocr_pages, "File": p.filename} for p in papers], width="stretch", hide_index=True)
