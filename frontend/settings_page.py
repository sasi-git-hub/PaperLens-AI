import streamlit as st

from . import components as C
from backend.pdf_processor import ocr_available


def render(ctx, sid):
    C.hero("Settings", "Provider status, retrieval and verification parameters, and workspace management.")
    st.subheader("Language-model providers")
    if st.button("Re-check providers"):
        ctx.generator.status(refresh=True)
    for p in ctx.generator.status():
        st.markdown(f"<div class='card' style='padding:.6rem .9rem'><b>{p['provider']}</b> "
                    f"{C.badge('available' if p['available'] else 'unavailable', 'ok' if p['available'] else 'bad')}"
                    f"{C.badge('strong' if p['strong'] else 'basic', 'info')}{C.badge('vision', 'info') if p['vision'] else ''}"
                    f"<br><span class='small'>{p['detail']}</span></div>", unsafe_allow_html=True)
    st.caption("Keys are read from environment variables / `.env` (see `.env.example`) and are never stored by the app.")
    ok, why = ocr_available()
    st.markdown(f"**OCR:** {C.badge('available' if ok else 'unavailable', 'ok' if ok else 'warn')} {'' if ok else why}", unsafe_allow_html=True)
    ver = ctx.verifier.status()
    st.markdown(f"**Verifier:** {ver['method']} ({ver['model']})" + (f" — NLI unavailable: {ver['error']}" if ver['error'] else ""))

    s = ctx.settings
    st.subheader("Parameters")
    with st.form("settings"):
        c1, c2 = st.columns(2)
        provider = c1.selectbox("LLM provider", ["auto", "anthropic", "openai", "ollama", "local", "extractive"],
                                index=["auto", "anthropic", "openai", "ollama", "local", "extractive"].index(s.llm_provider))
        anth = c2.text_input("Anthropic model", s.anthropic_model)
        o1, o2 = st.columns(2)
        oa = o1.text_input("OpenAI-compatible model", s.openai_model)
        oburl = o2.text_input("OpenAI-compatible base URL", s.openai_base_url)
        ol1, ol2 = st.columns(2)
        om = ol1.text_input("Ollama model", s.ollama_model)
        ou = ol2.text_input("Ollama URL", s.ollama_url)
        r1, r2, r3, r4 = st.columns(4)
        bm = r1.number_input("BM25 top-k", 5, 200, s.bm25_k)
        dk = r2.number_input("Dense top-k", 5, 200, s.dense_k)
        fk = r3.number_input("Final top-k", 1, 20, s.final_k)
        rk = r4.number_input("RRF constant", 1, 200, s.rrf_k)
        v1, v2, v3, v4 = st.columns(4)
        sup = v1.slider("Supported ≥", 0.2, 0.95, s.support_threshold, 0.05)
        par = v2.slider("Partial ≥", 0.05, 0.9, s.partial_threshold, 0.05)
        mr = v3.number_input("Max correction retries", 0, 5, s.max_retries)
        mc = v4.slider("Min query coverage", 0.0, 1.0, s.min_query_coverage, 0.02)
        rer = st.toggle("Use cross-encoder reranking by default", s.use_reranker)
        if st.form_submit_button("Save", type="primary"):
            ctx.update_settings(dict(llm_provider=provider, anthropic_model=anth, openai_model=oa, openai_base_url=oburl,
                                     ollama_model=om, ollama_url=ou, bm25_k=int(bm), dense_k=int(dk), final_k=int(fk), rrf_k=int(rk),
                                     support_threshold=float(sup), partial_threshold=float(par), max_retries=int(mr),
                                     min_query_coverage=float(mc), use_reranker=bool(rer)))
            st.success("Saved.")
            st.rerun()
    st.subheader("Workspaces")
    c1, c2 = st.columns(2)
    name = c1.text_input("New workspace name")
    if c1.button("Create workspace") and name.strip():
        ctx.db.create_session(name.strip())
        st.rerun()
    if c2.button("Delete current workspace (and its papers)", disabled=len(ctx.db.list_sessions()) < 2):
        import shutil
        from pathlib import Path
        for pth in ctx.db.delete_session(sid):
            Path(pth).unlink(missing_ok=True)
        shutil.rmtree(f"vector_store/{sid}", ignore_errors=True)
        st.session_state.pop("sid", None)
        st.rerun()
