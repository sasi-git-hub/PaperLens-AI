import pymupdf
import pytest

from backend.chunking import chunk_document
from backend.pdf_processor import PDFError, ocr_available, parse_pdf, validate_pdf
from tests.helpers import build_pdf, paper_a


def test_rejects_empty_non_pdf_and_corrupted():
    with pytest.raises(PDFError, match="empty"):
        validate_pdf(b"", "e.pdf")
    with pytest.raises(PDFError, match="not a PDF"):
        validate_pdf(b"hello world", "x.pdf")
    with pytest.raises(PDFError):
        validate_pdf(paper_a()[:400], "trunc.pdf")           # truncated file


def test_rejects_password_protected(tmp_path):
    doc = pymupdf.open(); doc.new_page().insert_text((50, 50), "secret text here for the test")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(PDFError, match="password"):
        validate_pdf(data, "enc.pdf")


def test_size_limit(monkeypatch):
    import backend.pdf_processor as pp
    monkeypatch.setattr(pp, "MAX_UPLOAD_MB", 0)
    with pytest.raises(PDFError, match="limit"):
        validate_pdf(paper_a(), "big.pdf")


def test_physical_pages_and_printed_labels(tmp_path):
    f = tmp_path / "a.pdf"; f.write_bytes(paper_a())
    parsed = parse_pdf(f, tmp_path / "assets")
    assert parsed.n_pages == 4
    assert [p.page for p in parsed.pages] == [1, 2, 3, 4]
    assert [p.label for p in parsed.pages] == ["i", "ii", "1", "2"]        # front matter keeps its own labels
    assert parsed.title.startswith("Efficient Widget Sorting")
    assert "Graph Sorter" in parsed.abstract


def test_headings_and_chunk_pages(tmp_path):
    f = tmp_path / "a.pdf"; f.write_bytes(paper_a())
    rows = chunk_document(parse_pdf(f, tmp_path / "a"), 1, "s")
    method = [r for r in rows if "Adam optimizer" in r["text"]]
    assert method and method[0]["page"] == 3 and method[0]["page_label"] == "1"
    assert method[0]["section"].lower().endswith("method")
    lim = [r for r in rows if "cannot handle widgets" in r["text"]][0]
    assert lim["page"] == 4 and "limitation" in lim["section"].lower()
    assert all(r["page"] >= 1 for r in rows)


def test_table_extraction_with_caption(tmp_path):
    doc = pymupdf.open(); pg = doc.new_page()
    pg.insert_text((60, 70), "Table 1: Accuracy of models on the test set.", fontsize=9)
    rows = [["Model", "Accuracy", "F1"], ["A", "91.5", "88.0"], ["B", "89.2", "85.1"]]
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            rect = pymupdf.Rect(60 + 100 * j, 90 + 22 * i, 160 + 100 * j, 112 + 22 * i)
            pg.draw_rect(rect); pg.insert_textbox(rect + (3, 3, 0, 0), c, fontsize=10)
    pg.insert_textbox(pymupdf.Rect(60, 200, 540, 300), "Body text of the paper continues here with several words to fill the page.", fontsize=10)
    f = tmp_path / "t.pdf"; doc.save(f)
    parsed = parse_pdf(f, tmp_path / "x")
    assert parsed.tables and parsed.tables[0].label == "Table 1" and parsed.tables[0].structured
    assert "91.5" in parsed.tables[0].markdown and parsed.tables[0].page == 1


def test_scanned_page_is_flagged_or_ocrd(tmp_path):
    """An image-only page must either be OCR'd (Tesseract present) or produce an explicit warning — never silently empty."""
    text_doc = pymupdf.open(); text_doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 500, 300), "Scanned page text for optical character recognition testing. " * 5)
    png = text_doc[0].get_pixmap(dpi=150).tobytes("png")
    doc = pymupdf.open()
    doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 500, 300), "A normal text page with enough characters to be indexed properly by the parser.", fontsize=11)
    pg = doc.new_page(); pg.insert_image(pg.rect, stream=png)
    f = tmp_path / "s.pdf"; doc.save(f)
    parsed = parse_pdf(f, tmp_path / "x")
    ok, _ = ocr_available()
    if ok:
        assert parsed.ocr_pages == 1 and "recognition" in parsed.pages[1].text.lower()
    else:
        assert any("OCR is unavailable" in w for w in parsed.warnings)


def test_pdf_without_text_is_rejected(tmp_path):
    doc = pymupdf.open(); doc.new_page()
    f = tmp_path / "blank.pdf"; doc.save(f)
    with pytest.raises(PDFError, match="No extractable text"):
        parse_pdf(f, tmp_path / "x")
