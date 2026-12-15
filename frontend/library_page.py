import streamlit as st

from . import components as C


def render(ctx, sid):
    C.hero("My research library", "Browse, inspect and manage the papers stored persistently in this workspace.")
    papers = ctx.db.list_papers(sid)
    if not papers:
        C.need_papers(ctx, sid)
        return
    q = st.text_input("Filter by title or author", "")
    for p in papers:
        if q and q.lower() not in (p.title + p.authors).lower():
            continue
        with st.expander(f"📄 {p.title}"):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**Authors:** {p.authors or '—'}  \n**Year (est.):** {p.year or '—'} · **Pages:** {p.n_pages} · "
                            f"**Tables:** {p.n_tables} · **Figures:** {p.n_figures} · **OCR pages:** {p.ocr_pages}  \n"
                            f"<span class='small'>{p.filename} · uploaded {p.created_at.replace('T', ' ')}</span>", unsafe_allow_html=True)
                if p.abstract:
                    st.markdown(f'<div class="passage"><b>Abstract</b><br>{p.abstract}</div>', unsafe_allow_html=True)
                chunks = ctx.db.get_chunks(sid, [p.id])
                secs = {}
                for c in chunks:
                    secs.setdefault(c.section, set()).add(c.page)
                st.caption("Detected sections: " + " · ".join(f"{s} (p.{min(pg)})" for s, pg in list(secs.items())[:18]))
                page = st.number_input("Preview PDF page", 1, p.n_pages, 1, key=f"prev_{p.id}")
                if st.toggle("Show page", key=f"showpg_{p.id}"):
                    png = C.render_pdf_page(p.path, int(page))
                    if png:
                        st.image(png, width="stretch")
            with c2:
                confirm = st.checkbox("Confirm delete", key=f"cf_{p.id}")
                if st.button("🗑️ Delete", key=f"del_{p.id}", disabled=not confirm):
                    ctx.ingestor.delete_paper(p.id)
                    ctx.retriever.invalidate(sid)
                    st.rerun()
