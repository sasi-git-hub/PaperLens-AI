import streamlit as st

from . import components as C
from backend.paper_comparator import FIELDS
from backend.research_analyzer import ASPECTS, NOT_REPORTED


def render(ctx, sid):
    C.hero("Multi-paper comparison", "Objectives, methods, datasets, metrics, results and limitations side by side. Missing information is shown as “Not reported”.")
    if not C.need_papers(ctx, sid):
        return
    C.llm_banner(ctx)
    papers, sel = C.paper_select(ctx, sid, f"cmp_sel_{sid}", "Papers to compare")
    fields = st.multiselect("Aspects", FIELDS, default=FIELDS, format_func=lambda f: ASPECTS[f]["label"])
    if len(sel) < 2:
        C.notice("Select at least two papers.", "info")
        return
    if st.button("Compare", type="primary"):
        with st.spinner("Extracting evidence for each paper and aspect…"):
            st.session_state[f"cmp_{sid}"] = (ctx.comparator.compare(sid, sel, fields), sel)
    if f"cmp_{sid}" in st.session_state:
        table, used = st.session_state[f"cmp_{sid}"]
        df = ctx.comparator.to_dataframe(table, used)
        st.dataframe(df, width="stretch", height=min(120 + 70 * len(df), 700))
        st.download_button("Download CSV", df.to_csv().encode(), "comparison.csv", "text/csv")
        C.notice("Values are condensed from, or are verbatim excerpts of, the papers; page numbers refer to the PDF. "
                 "Cells that read “Not reported” mean no qualifying statement was found — not that the paper lacks it.", "info")
        st.subheader("Evidence behind each cell")
        for f, cells in table.items():
            with st.expander(ASPECTS[f]["label"]):
                for p in used:
                    c = cells[p.id]
                    st.markdown(f"**{p.title[:70]}** — {c.value if c.status != 'not reported' else NOT_REPORTED}")
                    for fi in c.findings:
                        st.markdown(f'<div class="passage">{fi.text}<div class="small">PDF p.{fi.page} · {fi.section} · {fi.method}</div></div>', unsafe_allow_html=True)
