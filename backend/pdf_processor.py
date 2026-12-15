"""Robust PDF ingestion: validation, column-aware text, headings, tables, figures, OCR, true page numbers."""
from __future__ import annotations

import logging
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from config import MAX_UPLOAD_MB
from .textutils import normalize_ws

log = logging.getLogger(__name__)

SECTION_NAMES = {
    "abstract", "introduction", "background", "related work", "preliminaries", "method", "methods", "methodology",
    "approach", "model", "model architecture", "experiments", "experimental setup", "experimental results", "results",
    "evaluation", "analysis", "discussion", "limitations", "conclusion", "conclusions", "future work",
    "acknowledgements", "acknowledgments", "references", "appendix", "training", "datasets", "ablation studies",
}
_NUM_HEAD = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.|[IVX]+\.)\s+[A-Z][^.!?]{1,90}$")
# A caption needs a separator after the number ("Table 2: ..."); "Table 2 shows ..." is body text.
_CAPTION = re.compile(r"^\s*(Table|Figure|Fig\.?)\s*(\d+|[IVX]+)\s*[:.\-–—]\s*(.*)", re.S)


class PDFError(Exception):
    """User-presentable ingestion failure (invalid, corrupted, encrypted, empty, too large)."""


@dataclass
class Block:
    text: str
    size: float
    bold: bool
    bbox: tuple
    is_heading: bool = False


@dataclass
class PageContent:
    page: int
    label: str
    blocks: list[Block]
    ocr: bool = False

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)


@dataclass
class TableItem:
    page: int
    label: str
    caption: str
    markdown: str
    n_rows: int
    structured: bool
    extractor: str = "pymupdf"          # pymupdf (ruled grid) | pdfplumber (layout-inferred, less reliable)


@dataclass
class FigureItem:
    page: int
    label: str
    caption: str
    image_path: str | None


@dataclass
class ParsedPDF:
    title: str
    authors: str
    abstract: str
    year: str
    n_pages: int
    pages: list[PageContent]
    tables: list[TableItem] = field(default_factory=list)
    figures: list[FigureItem] = field(default_factory=list)
    ocr_pages: int = 0
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ validation
def validate_pdf(data: bytes, filename: str = "") -> None:
    if not data:
        raise PDFError(f"'{filename}' is empty (0 bytes).")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise PDFError(f"'{filename}' exceeds the {MAX_UPLOAD_MB} MB upload limit.")
    if not data.lstrip()[:1024].startswith(b"%PDF"):
        raise PDFError(f"'{filename}' is not a PDF file (missing %PDF header).")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # corrupted / truncated
        raise PDFError(f"'{filename}' is corrupted or unreadable: {e}") from e
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise PDFError(f"'{filename}' is password-protected.")
        if doc.page_count == 0:
            raise PDFError(f"'{filename}' contains no pages.")
        first_text = doc.load_page(0).get_text("text")      # force parse to catch broken xref/streams
        if doc.is_repaired and not any(len(doc.load_page(i).get_text("text").strip()) > 10 for i in range(doc.page_count)):
            raise PDFError(f"'{filename}' is damaged (truncated or corrupted) and no content could be recovered.")
    except PDFError:
        raise
    except Exception as e:
        raise PDFError(f"'{filename}' is corrupted: {e}") from e
    finally:
        doc.close()


# ------------------------------------------------------------------ OCR
def ocr_available() -> tuple[bool, str]:
    try:
        import pytesseract
    except ImportError:
        return False, "pytesseract is not installed"
    if not shutil.which("tesseract"):
        return False, "the Tesseract binary was not found (install it, e.g. `brew install tesseract`)"
    return True, "ok"


def _ocr_page(page: pymupdf.Page) -> str:
    import pytesseract
    from PIL import Image
    import io
    pix = page.get_pixmap(dpi=200)
    return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))


# ------------------------------------------------------------------ layout helpers
def _page_blocks(page: pymupdf.Page) -> list[Block]:
    d = page.get_text("dict")
    blocks: list[Block] = []
    for b in d["blocks"]:
        if b.get("type") != 0:
            continue
        lines, sizes, bold_chars, chars = [], [], 0, 0
        for ln in b["lines"]:
            if abs(ln["dir"][0] - 1) > 0.1:            # rotated text (arXiv watermark, side labels)
                continue
            txt = "".join(s["text"] for s in ln["spans"]).strip()
            if not txt:
                continue
            lines.append(txt)
            for s in ln["spans"]:
                n = len(s["text"].strip())
                sizes += [s["size"]] * n
                chars += n
                if s["flags"] & 16 or "bold" in s["font"].lower():
                    bold_chars += n
        if not lines:
            continue
        text = ""
        for ln in lines:                               # de-hyphenate line breaks
            text = text[:-1] + ln if text.endswith("-") and ln[:1].islower() else (text + " " + ln if text else ln)
        blocks.append(Block(normalize_ws(text), sum(sizes) / max(len(sizes), 1), bold_chars > chars / 2, tuple(b["bbox"])))
    return _reading_order(blocks, page.rect.width)


def _reading_order(blocks: list[Block], width: float) -> list[Block]:
    """Column-aware ordering: full-width blocks split the page into bands; inside a band left column precedes right."""
    mid = width / 2
    full = lambda b: (b.bbox[2] - b.bbox[0]) > 0.62 * width
    ordered, band = [], []

    def flush():
        left = sorted([b for b in band if (b.bbox[0] + b.bbox[2]) / 2 < mid], key=lambda b: b.bbox[1])
        right = sorted([b for b in band if (b.bbox[0] + b.bbox[2]) / 2 >= mid], key=lambda b: b.bbox[1])
        ordered.extend(left + right); band.clear()

    for b in sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0])):
        if full(b):
            flush(); ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


def _is_heading(b: Block, body: float) -> bool:
    t = b.text
    words = len(t.split())
    if words == 0 or words > 14 or t.endswith((",", ";")) or _CAPTION.match(t):
        return False
    if t.lower().strip(" .:0123456789") in SECTION_NAMES:
        return True
    toks = t.split()
    digit_toks = sum(any(ch.isdigit() for ch in w) for w in toks[1:] if not re.fullmatch(r"\d+(\.\d+)*\.?", w))
    if "#" in t or digit_toks >= 2 or (words >= 4 and sum(w[:1].isupper() for w in toks) == words and not _NUM_HEAD.match(t)):
        return False                    # table header rows / axis labels, not section titles
    if words == 1:                      # lone words are figure labels / names unless a known section title
        return False
    if _NUM_HEAD.match(t) and (b.bold or b.size >= body * 1.05):
        return True
    return (b.size >= body * 1.15 and words <= 10 and not t.endswith(".")) or (b.bold and words <= 8 and t[0].isupper() and not t.endswith("."))


def _strip_repeating(pages: list[PageContent]) -> None:
    """Drop running headers/footers/page numbers: short lines near edges repeated on many pages."""
    if len(pages) < 3:
        return
    norm = lambda t: re.sub(r"\d+", "#", t.lower())
    cnt = Counter(norm(b.text) for p in pages for b in p.blocks if len(b.text) < 80)
    for p in pages:
        p.blocks = [b for b in p.blocks
                    if not (len(b.text) < 80 and cnt[norm(b.text)] >= max(3, len(pages) * 0.6)) and not re.fullmatch(r"\d{1,4}", b.text)]


# ------------------------------------------------------------------ main parser
def parse_pdf(path: str | Path, assets_dir: str | Path | None = None, ocr: bool = True, extract_visuals: bool = True) -> ParsedPDF:
    path = Path(path)
    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise PDFError(f"Cannot open {path.name}: {e}") from e
    warnings: list[str] = []
    try:
        if doc.needs_pass:
            doc.authenticate("")
        pages: list[PageContent] = []
        ocr_ok, ocr_reason = ocr_available()
        ocr_count = 0
        for i in range(doc.page_count):
            page = doc.load_page(i)
            label = (page.get_label() or "").strip() or str(i + 1)
            blocks = _page_blocks(page)
            is_ocr = False
            if sum(len(b.text) for b in blocks) < 25:           # scanned / image-only page
                if ocr and ocr_ok:
                    try:
                        txt = _ocr_page(page)
                        txt = re.sub(r"(\w)-[ \t]*\n\s*([a-z])", r"\1\2", txt)                 # join words hyphenated across OCR line breaks
                        blocks = [Block(normalize_ws(p), 10.0, False, (0, 0, 0, 0)) for p in re.split(r"\n\s*\n", txt) if p.strip()]
                        is_ocr = bool(blocks); ocr_count += is_ocr
                    except Exception as e:
                        warnings.append(f"OCR failed on page {i + 1}: {e}")
                elif page.get_images() or page.get_drawings():
                    warnings.append(f"Page {i + 1} looks scanned but OCR is unavailable: {ocr_reason}.")
            pages.append(PageContent(i + 1, label, blocks, is_ocr))
        _strip_repeating(pages)

        sizes = Counter()
        for p in pages:
            for b in p.blocks:
                sizes[round(b.size)] += len(b.text)
        body = float(sizes.most_common(1)[0][0]) if sizes else 10.0
        for p in pages:
            for b in p.blocks:
                b.is_heading = _is_heading(b, body)

        if sum(len(p.text) for p in pages) < 50:
            raise PDFError(f"No extractable text found in {path.name}" +
                           ("" if ocr_ok else f" (scanned PDF; OCR unavailable: {ocr_reason})") + ".")

        title, authors, abstract = _front_matter(doc, pages, body)
        parsed = ParsedPDF(title or path.stem.replace("_", " "), authors, abstract, _year(doc, pages), doc.page_count,
                           pages, ocr_pages=ocr_count, warnings=warnings)
        if extract_visuals:
            try:
                parsed.tables = _extract_tables(doc, pages)
                parsed.figures = _extract_figures(doc, pages, Path(assets_dir) if assets_dir else None)
            except Exception as e:                                # visuals are best-effort, never fatal
                log.exception("visual extraction failed")
                parsed.warnings.append(f"Table/figure extraction partially failed: {e}")
        return parsed
    finally:
        doc.close()


def _front_matter(doc, pages, body):
    meta_title = (doc.metadata or {}).get("title", "").strip()
    first = pages[0].blocks
    title = ""
    cand = [b for b in first[:25] if not b.is_heading or True]
    if cand:
        top = max(b.size for b in cand if len(b.text) > 3 and not _CAPTION.match(b.text)) if cand else 0
        parts = [b for b in cand if abs(b.size - top) < 0.6 and b.bbox[1] < pages[0].blocks[-1].bbox[3] * 0.5]
        title = normalize_ws(" ".join(b.text for b in parts[:3]))
    if len(title) < 8 or title.lower().startswith("arxiv") or len(title.split()) > 30:
        title = meta_title if len(meta_title) >= 8 else title
    authors, abstract = "", ""
    idx = next((i for i, b in enumerate(first) if b.text.lower().strip(" .:—-") == "abstract"
                or b.text.lower().startswith("abstract")), None)
    if idx is not None:
        if first[idx].text.lower().strip(" .:—-") == "abstract":
            body_blocks = []
            for b in first[idx + 1:]:
                if b.is_heading and body_blocks:
                    break
                body_blocks.append(b.text)
            abstract = normalize_ws(" ".join(body_blocks))
        else:
            abstract = re.sub(r"^abstract[\s.:—-]*", "", first[idx].text, flags=re.I)
        tb = [i for i, b in enumerate(first) if b.text in title]
        start = (tb[-1] + 1) if tb else 0
        authors = normalize_ws(" ".join(b.text for b in first[start:idx]))[:300]
    return title, authors, abstract[:3000]


def _year(doc, pages) -> str:
    """Latest year printed on page 1 (venue/date line), capped by the PDF creation year; metadata as fallback."""
    m = re.search(r"(19|20)\d{2}", (doc.metadata or {}).get("creationDate", ""))
    cap = int(m.group(0)) if m else 2100
    years = [int(y) for y in re.findall(r"\b((?:19[89]\d|20\d{2}))\b", pages[0].text[:3500]) if int(y) <= cap]
    return str(max(years)) if years else (m.group(0) if m else "")


def _captions(pages) -> dict[int, list[tuple[str, str, str, Block]]]:
    out: dict[int, list] = {}
    for p in pages:
        for b in p.blocks:
            m = _CAPTION.match(b.text)
            if m and len(b.text) > 12:
                kind = "Table" if m.group(1).lower().startswith("table") else "Figure"
                out.setdefault(p.page, []).append((kind, f"{kind} {m.group(2)}", b.text, b))
    return out


def _extract_tables(doc, pages) -> list[TableItem]:
    caps = _captions(pages)
    items: list[TableItem] = []
    for p in pages:
        page = doc.load_page(p.page - 1)
        page_caps = [c for c in caps.get(p.page, []) if c[0] == "Table"]
        used = set()
        try:
            found = page.find_tables().tables
        except Exception:
            found = []
        for t in found:
            # Read each cell from its bounding box: Table.extract() joins glyphs in a way that scrambles decimals
            # ("91.5" -> "915 ."), which would silently corrupt numbers.
            rows = [[normalize_ws(page.get_textbox(pymupdf.Rect(c))) if c else "" for c in row.cells] for row in t.rows]
            rows = [r for r in rows if any(r)]
            if len(rows) < 2 or max(len(r) for r in rows) < 2:
                continue
            cap = min(page_caps, key=lambda c: min(abs(c[3].bbox[3] - t.bbox[1]), abs(c[3].bbox[1] - t.bbox[3])), default=None)
            if cap and min(abs(cap[3].bbox[3] - t.bbox[1]), abs(cap[3].bbox[1] - t.bbox[3])) > 90:
                cap = None
            if cap:
                used.add(cap[1])
            md = _to_markdown(rows)
            items.append(TableItem(p.page, cap[1] if cap else f"Table (p.{p.page})", cap[2] if cap else "", md, len(rows), True))
        for kind, label, text, blk in page_caps:                # caption seen but PyMuPDF found no grid
            if label not in used and not any(i.label == label and i.structured for i in items):
                rows = _pdfplumber_rows(doc.name, p.page, blk.bbox)
                if rows:
                    items.append(TableItem(p.page, label, text, _to_markdown(rows), len(rows), True, "pdfplumber"))
                else:
                    items.append(TableItem(p.page, label, text, "", 0, False))
    best: dict[str, TableItem] = {}
    for it in items:
        if it.label not in best or (it.structured and not best[it.label].structured):
            best[it.label] = it
    return sorted(best.values(), key=lambda t: (t.page, t.label))


def _pdfplumber_rows(pdf_path: str, page_no: int, cap_bbox: tuple) -> list[list[str]]:
    """Fallback for tables drawn without ruling lines: pdfplumber text-alignment strategy on the region next to the caption."""
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[page_no - 1]
            x0, y0, x1, y1 = cap_bbox
            W, H = float(page.width), float(page.height)
            col = (max(0.0, x0 - 10), min(W, max(x1 + 10, x0 + 0.45 * W)))
            for region in ((col[0], y1, col[1], min(H, y1 + 260)), (col[0], max(0.0, y0 - 260), col[1], y0)):   # below, then above
                crop = page.crop(region)
                rows = crop.extract_table({"vertical_strategy": "text", "horizontal_strategy": "text",
                                           "snap_tolerance": 4, "min_words_vertical": 2, "min_words_horizontal": 1})
                rows = [[normalize_ws(str(c or "")) for c in r] for r in (rows or [])]
                rows = [r for r in rows if any(r)]
                numeric = sum(any(ch.isdigit() for ch in c) for r in rows for c in r)
                cells = sum(len(r) for r in rows) or 1
                flat = [c for r in rows for c in r if c]
                broken = sum(bool(re.search(r"\d\s\.(\s|$)", c)) for c in flat)           # "84 4 ." = split decimals
                frag = sum(1 for c in flat if re.fullmatch(r"[A-Za-z]{1,3}", c))               # stray word fragments
                if (len(rows) >= 3 and max((len(r) for r in rows), default=0) >= 2 and numeric / cells > 0.3
                        and broken == 0 and frag <= 0.15 * max(len(flat), 1)):
                    return rows[:60]
    except Exception as e:
        log.debug("pdfplumber fallback failed: %s", e)
    return []


def _to_markdown(rows: list[list[str]]) -> str:
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _extract_figures(doc, pages, assets_dir: Path | None) -> list[FigureItem]:
    caps = _captions(pages)
    items: list[FigureItem] = []
    for p in pages:
        page_caps = [c for c in caps.get(p.page, []) if c[0] == "Figure"]
        if not page_caps:
            continue
        page = doc.load_page(p.page - 1)
        rects = []
        for img in page.get_images(full=True):
            try:
                rects += list(page.get_image_rects(img[0]))
            except Exception:
                pass
        try:
            rects += [d["rect"] for d in page.get_drawings() if d["rect"].width > 2 or d["rect"].height > 2]
        except Exception:
            pass
        for _, label, text, blk in page_caps:
            x0, y0, x1, y1 = blk.bbox
            col = (x0 - 20, x1 + 20)
            region = [r for r in rects if r.y1 <= y0 + 3 and r.y0 >= y0 - 520 and r.x1 >= col[0] and r.x0 <= col[1]]
            path = None
            if region and assets_dir is not None:
                u = pymupdf.Rect(min(r.x0 for r in region), min(r.y0 for r in region),
                                 max(r.x1 for r in region), max(r.y1 for r in region))
                u = (u + (-4, -4, 4, 4)) & page.rect
                if u.height > 40 and u.width > 40:
                    assets_dir.mkdir(parents=True, exist_ok=True)
                    path = str(assets_dir / f"p{p.page}_{label.replace(' ', '').lower()}.png")
                    page.get_pixmap(clip=u, dpi=150).save(path)
            items.append(FigureItem(p.page, label, text, path))
    best: dict[str, FigureItem] = {}
    for it in items:
        if it.label not in best or (it.image_path and not best[it.label].image_path):
            best[it.label] = it
    return sorted(best.values(), key=lambda f: (f.page, f.label))
