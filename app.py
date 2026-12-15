"""PaperLens AI — Streamlit entry point.   Run:  streamlit run app.py"""
import sys
import hmac
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

st.set_page_config(page_title="PaperLens AI", page_icon="📚", layout="wide")


def require_app_password() -> None:
    """Protect a hosted shared workspace when PAPERLENS_APP_PASSWORD is configured."""
    expected = os.getenv("PAPERLENS_APP_PASSWORD", "")
    if not expected:
        try:
            expected = st.secrets.get("PAPERLENS_APP_PASSWORD", "")
        except Exception:
            # Local development can run without a secrets.toml file.
            pass
    if not expected:
        return
    if st.session_state.get("paperlens_authenticated"):
        return
    st.title("PaperLens AI")
    st.caption("Enter the workspace password to continue.")
    supplied = st.text_input("Workspace password", type="password")
    if st.button("Continue", type="primary"):
        if hmac.compare_digest(supplied, expected):
            st.session_state["paperlens_authenticated"] = True
            st.rerun()
        st.error("That password wasn’t recognized.")
    st.stop()


require_app_password()

from backend.services import AppContext
from frontend import (chat_page, comparison_page, components, dashboard, evaluation_page, explorer_page, figure_page,
                      library_page, limitation_page, research_gap_page, settings_page, upload_page)

PAGES = {
    "🏠 Home Dashboard": dashboard,
    "📤 Upload Research Papers": upload_page,
    "📚 My Research Library": library_page,
    "💬 Research Paper Chat": chat_page,
    "🔎 Hybrid Retrieval Explorer": explorer_page,
    "⚖️ Multi-Paper Comparison": comparison_page,
    "🧱 Research Limitation Analyzer": limitation_page,
    "💡 Research Gap Discovery": research_gap_page,
    "🖼️ Figure and Table Analysis": figure_page,
    "📊 Evaluation Dashboard": evaluation_page,
    "⚙️ Settings": settings_page,
}


@st.cache_resource(show_spinner="Starting PaperLens AI…")
def get_ctx() -> AppContext:
    use_nli = os.getenv("PAPERLENS_USE_NLI", "1").lower() not in {"0", "false", "no"}
    try:
        use_nli = str(st.secrets.get("PAPERLENS_USE_NLI", use_nli)).lower() not in {"0", "false", "no"}
    except Exception:
        pass
    return AppContext(use_nli=use_nli)


def main() -> None:
    components.inject_css()
    ctx = get_ctx()
    with st.sidebar:
        st.markdown('<div class="brand"><div class="logo">P</div><div><div class="name">PaperLens AI</div>'
                    '<div class="tag">Evidence-grounded paper analysis</div></div></div>', unsafe_allow_html=True)
        sessions = ctx.db.list_sessions()
        ids = [s.id for s in sessions]
        cur = st.session_state.get("sid", ids[0])
        sid = st.selectbox("Workspace", ids, index=ids.index(cur) if cur in ids else 0,
                           format_func=lambda i: next(s.name for s in sessions if s.id == i))
        st.session_state["sid"] = sid
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.divider()
        prov, _ = ctx.generator.resolve()
        st.caption(f"LLM: **{prov.name}**  \nEmbeddings: **{ctx.retriever.embedder.backend}**  \n"
                   f"Reranker: **{ctx.retriever.reranker.backend}**")
    try:
        PAGES[page].render(ctx, sid)
    except Exception as e:              # last-resort guard: never show a raw traceback to the user
        import logging
        logging.getLogger("paperlens").exception("page crashed")
        st.error(f"Something went wrong on this page: {e}. Details were written to logs/paperlens.log.")


main()
