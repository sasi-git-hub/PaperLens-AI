import streamlit as st

from . import components as C

EXAMPLES = ["What is the main objective of this paper?", "Which algorithm is used?", "What dataset is used?",
            "What methodology is proposed?", "What are the experimental results?", "What are the limitations?",
            "What future work is suggested?", "What are the contributions?"]


def render(ctx, sid):
    C.hero("Research paper chat", "Answers use retrieved evidence only; every claim is verified and cited to a PDF page.")
    if not C.need_papers(ctx, sid):
        return
    C.llm_banner(ctx)
    with st.expander("Options", expanded=False):
        papers, sel = C.paper_select(ctx, sid, f"chat_sel_{sid}", "Restrict to papers")
        o1, o2, o3 = st.columns(3)
        mode = o1.selectbox("Retrieval", ["hybrid", "dense", "bm25"])
        rerank = o2.toggle("Cross-encoder rerank", ctx.settings.use_reranker)
        verify = o3.toggle("Claim verification", True)
    ids = [p.id for p in sel] if sel else None
    key = f"chat_{sid}"
    hist = st.session_state.setdefault(key, [])
    st.caption("Try: " + " · ".join(f"`{e}`" for e in EXAMPLES[:4]))
    for m in hist:
        with st.chat_message("user"):
            st.write(m["q"])
        with st.chat_message("assistant"):
            show_answer(ctx, m["a"], f"h{id(m)}")
    q = st.chat_input("Ask about the selected papers…")
    if q:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence, generating and verifying…"):
                a = ctx.qa.ask(sid, q, ids, mode=mode, rerank=rerank, verify=verify)
            show_answer(ctx, a, f"new{len(hist)}")
        hist.append({"q": q, "a": a})
    if hist and st.button("Clear conversation"):
        st.session_state[key] = []
        st.rerun()


def show_answer(ctx, a, key):
    if a.note:
        C.notice(a.note, "warn")
    if a.abstained:
        st.markdown(f'<div class="notice n-warn"><b>Insufficient evidence.</b> {a.text}<br><span class="small">Reason: {a.reason}</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(a.text)
        if not a.verified:
            C.notice("Claim verification was switched off for this answer — citations are the model's own and are unchecked.", "warn")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Faithfulness", f"{a.faithfulness:.0%}")
            m2.metric("Draft faithfulness", f"{a.draft_faithfulness:.0%}")
            m3.metric("Removed claims", len(a.removed))
            m4.metric("Corrections", a.revisions)
    if a.citations:
        st.markdown("**Citations** — click to inspect the supporting passage")
        for c in a.citations:
            C.show_citation(ctx, c, key)
    if a.results or a.removed:
        with st.expander("Claim-level verification"):
            C.show_claims(a.results, a.removed)
            if a.attempts:
                st.caption("Attempts: " + " → ".join(f"#{x.get('attempt', 0)}: {x.get('faithfulness', '–')}" for x in a.attempts))
    if a.retrieval:
        with st.expander("Retrieval & timing details"):
            t = {**a.retrieval.timings, **a.timings}
            st.caption(f"provider `{a.provider}` · mode `{a.retrieval.mode}` · reranked `{a.retrieval.reranked}` · "
                       f"coverage {a.retrieval.coverage:.2f} · " + " · ".join(f"{k.replace('_ms', '')} {v:.0f} ms" for k, v in t.items()))
