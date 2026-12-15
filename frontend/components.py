"""Reusable Streamlit UI pieces."""
from __future__ import annotations

import html
import re
from pathlib import Path

import pymupdf
import streamlit as st

from backend.evidence_verifier import PARTIAL, SUPPORTED, UNSUPPORTED, UNVERIFIED

CSS = Path(__file__).with_name("styles.css")


def inject_css() -> None:
    st.markdown(f"<style>{CSS.read_text()}</style>", unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi(col, value, label: str) -> None:
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{html.escape(label)}</div></div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "gray") -> str:
    return f'<span class="badge b-{kind}">{html.escape(text)}</span>'


def notice(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="notice n-{kind}">{html.escape(text)}</div>', unsafe_allow_html=True)


LABEL_STYLE = {SUPPORTED: ("ok", "ok"), PARTIAL: ("warn", "warn"), UNSUPPORTED: ("bad", "bad"), UNVERIFIED: ("gray", "")}


def label_badge(label: str) -> str:
    return badge(label, LABEL_STYLE.get(label, ("gray", ""))[0])


def highlight(text: str, snippet: str) -> str:
    """Wrap the cited snippet in <mark>, tolerant of line breaks/whitespace differences."""
    if not snippet:
        return html.escape(text)
    rx = re.compile(r"\s+".join(re.escape(w) for w in snippet.split()))
    m = rx.search(text)
    if not m:
        return html.escape(text)
    return html.escape(text[:m.start()]) + "<mark>" + html.escape(m.group(0)) + "</mark>" + html.escape(text[m.end():])


def render_pdf_page(pdf_path: str, page: int, snippet: str = "", zoom: float = 1.6):
    """Render a PDF page to an image with the cited text highlighted. Returns PNG bytes or None."""
    try:
        doc = pymupdf.open(pdf_path)
        pg = doc.load_page(page - 1)
        words = snippet.split()
        for n in (14, 9, 6):
            probe = " ".join(words[:n])
            if not probe:
                break
            rects = pg.search_for(probe)
            if rects:
                for r in rects:
                    pg.add_highlight_annot(r)
                break
        png = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
        doc.close()
        return png
    except Exception:
        return None


def show_citation(ctx, cite, key: str) -> None:
    """Expandable citation card: reference, supporting passage, and the original PDF page with highlight."""
    label = f"[{cite.n}] {cite.title[:60]} — PDF p.{cite.page}"
    with st.expander(label):
        st.markdown(f"**{cite.reference()}**  \n"
                    f"{badge('page-checked' if ctx.citations.check(cite) else 'unchecked', 'ok' if ctx.citations.check(cite) else 'warn')}"
                    f"{badge(cite.kind, 'info')}{badge(f'support {cite.score:.2f}', 'gray')}", unsafe_allow_html=True)
        st.markdown(f'<div class="passage">{highlight(cite.passage, cite.snippet)}</div>', unsafe_allow_html=True)
        paper = ctx.db.get_paper(cite.paper_id)
        if paper and st.toggle("Show original PDF page", key=f"pg_{key}_{cite.n}"):
            png = render_pdf_page(paper.path, cite.page, cite.snippet)
            if png:
                st.image(png, caption=f"{paper.title} — PDF page {cite.page}", width="stretch")
            else:
                st.caption("Page image unavailable.")


def show_claims(results, removed=None) -> None:
    for r in results:
        cls = {SUPPORTED: "ok", PARTIAL: "warn", UNSUPPORTED: "bad"}.get(r.label, "")
        kind = badge("inferred", "info") if r.claim.kind == "inferred" else badge("stated", "gray")
        ev = r.best
        where = f" · evidence: p.{ev.chunk.page} of “{ev.chunk.title[:40]}”" if ev else ""
        miss = ""
        if r.missing_numbers:
            miss += f" · numbers not in evidence: {', '.join(r.missing_numbers)}"
        if r.missing_entities:
            miss += f" · names not in evidence: {', '.join(r.missing_entities)}"
        st.markdown(f'<div class="claim {cls}">{html.escape(r.claim.text)}<div class="meta">{label_badge(r.label)}{kind}'
                    f'score {r.score:.2f}{html.escape(where)}{html.escape(miss)} {html.escape(r.note)}</div></div>', unsafe_allow_html=True)
    for r in removed or []:
        st.markdown(f'<div class="claim bad"><s>{html.escape(r.claim.text)}</s><div class="meta">{label_badge(r.label)}'
                    f'removed from the answer · score {r.score:.2f} {html.escape(r.note)}</div></div>', unsafe_allow_html=True)


def paper_select(ctx, sid: str, key: str, label: str = "Papers", default_all: bool = True, min_n: int = 0):
    papers = ctx.db.list_papers(sid)
    names = {p.id: f"{p.title[:70]}" for p in papers}
    sel = st.multiselect(label, list(names), default=list(names) if default_all else [], format_func=lambda i: names[i], key=key)
    return papers, [p for p in papers if p.id in sel]


def need_papers(ctx, sid: str) -> bool:
    if not ctx.db.list_papers(sid):
        notice("No papers in this workspace yet. Upload PDFs on the **Upload Research Papers** page first.", "warn")
        return False
    return True


def llm_banner(ctx) -> None:
    p, note = ctx.generator.resolve()
    if note:
        notice(note, "warn")
    if p.name == "extractive":
        notice("No language-model provider is available, so answers are verbatim evidence sentences (no synthesis). "
               "Set ANTHROPIC_API_KEY / OPENAI_API_KEY or start Ollama for abstractive answers — see Settings.", "info")
    elif not p.strong:
        notice(f"Using the small local model '{ctx.settings.local_llm_model}'. It is fast and private but weak, so claim verification matters more.", "info")
