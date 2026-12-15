"""Section-aware chunking. A chunk never crosses a PDF page, so every citation has an exact page."""
from __future__ import annotations

from .pdf_processor import ParsedPDF
from .textutils import split_sentences


def _windows(sentences: list[str], max_words: int, overlap_words: int) -> list[str]:
    out, cur, n = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and n + w > max_words:
            out.append(" ".join(cur))
            keep, kn = [], 0
            for t in reversed(cur):                     # carry trailing sentences as overlap
                if kn + len(t.split()) > overlap_words:
                    break
                keep.insert(0, t); kn += len(t.split())
            cur, n = keep, kn
        cur.append(s); n += w
    if cur and (not out or " ".join(cur) != out[-1]):
        out.append(" ".join(cur))
    return out


def chunk_document(parsed: ParsedPDF, paper_id: int, session_id: str, max_words: int = 170, overlap: int = 30) -> list[dict]:
    rows: list[dict] = []
    idx = 0
    section = "Front matter"
    for page in parsed.pages:
        buf: list[tuple[str, str]] = []         # (section, text) within this page
        for b in page.blocks:
            if b.is_heading and not (page.page == 1 and section == "Front matter" and b.text.lower().strip(" .:") != "abstract"):
                section = b.text.strip()
                continue
            if len(b.text) < 3:
                continue
            buf.append((section, b.text))
        # group consecutive blocks of the same section
        i = 0
        while i < len(buf):
            j, sec, texts = i, buf[i][0], []
            while j < len(buf) and buf[j][0] == sec:
                texts.append(buf[j][1]); j += 1
            sents = [s for t in texts for s in split_sentences(t)]
            for piece in _windows(sents, max_words, overlap):
                if len(piece.split()) >= 5:
                    rows.append(dict(paper_id=paper_id, session_id=session_id, page=page.page, page_label=page.label,
                                     section=sec, kind="text", text=piece, idx=idx, meta={"ocr": page.ocr}))
                    idx += 1
            i = j
    for t in parsed.tables:
        body = t.markdown if t.structured else "(table structure could not be extracted)"
        rows.append(dict(paper_id=paper_id, session_id=session_id, page=t.page, page_label=_label(parsed, t.page),
                         section="Tables", kind="table", text=f"{t.caption}\n{body}".strip()[:4000], idx=idx,
                         meta={"label": t.label, "caption": t.caption, "structured": t.structured, "markdown": t.markdown,
                              "extractor": t.extractor}))
        idx += 1
    for f in parsed.figures:
        rows.append(dict(paper_id=paper_id, session_id=session_id, page=f.page, page_label=_label(parsed, f.page),
                         section="Figures", kind="figure", text=f.caption, idx=idx,
                         meta={"label": f.label, "caption": f.caption, "image_path": f.image_path}))
        idx += 1
    return rows


def _label(parsed: ParsedPDF, page: int) -> str:
    return parsed.pages[page - 1].label
