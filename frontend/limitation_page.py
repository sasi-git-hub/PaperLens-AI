import streamlit as st

from . import components as C


def render(ctx, sid):
    C.hero("Research limitation analyzer", "Limitations and future work stated by the authors, each linked to the page it comes from.")
    if not C.need_papers(ctx, sid):
        return
    C.llm_banner(ctx)
    papers, sel = C.paper_select(ctx, sid, f"lim_sel_{sid}", "Papers")
    if not sel:
        return
    if st.button("Analyze", type="primary"):
        with st.spinner("Extracting…"):
            data = {p.id: (ctx.analyzer.extract(sid, p, "limitations", 6), ctx.analyzer.extract(sid, p, "future_work", 4)) for p in sel}
            from backend.gap_discovery import GapDiscovery
            lims = [f for l, _ in data.values() for f in l.findings]
            themes = ctx.gaps._cluster(lims, "limitation")
        st.session_state[f"lim_{sid}"] = (data, themes, sel)
    if f"lim_{sid}" not in st.session_state:
        return
    data, themes, used = st.session_state[f"lim_{sid}"]
    rec = [t for t in themes if t.recurring]
    if rec:
        st.subheader("Recurring limitations across papers")
        for t in rec:
            with st.expander(f"{t.label} — {len({f.paper_id for f in t.findings})} papers"):
                for f in t.findings:
                    st.markdown(f'<div class="passage">{f.text}<div class="small">{f.title[:60]} · PDF p.{f.page}</div></div>', unsafe_allow_html=True)
    for p in used:
        lim, fut = data[p.id]
        st.subheader(p.title[:90])
        c1, c2 = st.columns(2)
        for col, title, res in ((c1, "Stated limitations", lim), (c2, "Future work", fut)):
            with col:
                st.markdown(f"**{title}**")
                if not res.found:
                    st.caption("Not reported (no qualifying statement found in the extracted text).")
                for f in res.findings:
                    st.markdown(f'<div class="passage">{f.text}<div class="small">PDF p.{f.page} · {f.section} · {f.method}</div></div>', unsafe_allow_html=True)
        st.caption(f"Method: {lim.method}")
