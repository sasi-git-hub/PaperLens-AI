import streamlit as st

from . import components as C


def render(ctx, sid):
    C.hero("Research gap discovery", "Potential gaps inferred from limitations, future work and methodological differences across your papers.")
    if not C.need_papers(ctx, sid):
        return
    C.llm_banner(ctx)
    papers, sel = C.paper_select(ctx, sid, f"gap_sel_{sid}", "Papers")
    if len(sel) < 2:
        C.notice("Select at least two papers to compare limitations and methods.", "info")
        return
    if st.button("Discover potential gaps", type="primary"):
        with st.spinner("Extracting limitations, future work and method/evaluation differences…"):
            st.session_state[f"gap_{sid}"] = (ctx.gaps.analyze(sid, sel), sel)
    if f"gap_{sid}" not in st.session_state:
        return
    rep, used = st.session_state[f"gap_{sid}"]
    C.notice(rep.disclaimer, "warn")
    st.subheader("Potential research opportunities")
    if not rep.opportunities:
        st.caption("No opportunity could be derived from the extracted evidence.")
    for i, o in enumerate(rep.opportunities, 1):
        st.markdown(f"<div class='card'>{C.badge(o.label, 'warn')}{C.badge(o.kind, 'gray')}<br>{o.text}</div>", unsafe_allow_html=True)
        with st.expander(f"Evidence for #{i}"):
            for f in o.basis:
                st.markdown(f'<div class="passage">{f.text}<div class="small">{f.title[:60]} · PDF p.{f.page}</div></div>', unsafe_allow_html=True)
    st.subheader("Methodological / evaluation differences")
    for d in rep.differences:
        st.markdown(f"<div class='card'>{C.badge(d.label, 'info')} {d.text}</div>", unsafe_allow_html=True)
    if not rep.differences:
        st.caption("No clear differences extracted.")
    st.subheader("Limitation & future-work themes")
    for t in rep.themes:
        with st.expander(f"{'🔁 ' if t.recurring else ''}{t.kind.replace('_', ' ')}: {t.label} ({len(t.findings)})"):
            for f in t.findings:
                st.markdown(f'<div class="passage">{f.text}<div class="small">{f.title[:60]} · PDF p.{f.page}</div></div>', unsafe_allow_html=True)
