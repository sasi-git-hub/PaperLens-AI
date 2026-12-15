"""Simulated user interactions through the real Streamlit app (headless AppTest)."""
from pathlib import Path

import pymupdf
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import backend.services as services
from backend.pdf_processor import ocr_available
from tests.conftest import SAMPLES

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def app(sample_ctx, monkeypatch):
    monkeypatch.setattr(services, "DB_PATH", sample_ctx.db.path)
    sample_ctx.db.create_session("Empty", "empty_ws")                      # must exist before the app loads its workspace list
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    return at


def goto(at, label):
    at.sidebar.radio[0].set_value(label).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def text_of(at):
    return " ".join(m.value for m in at.markdown)


def test_chat_question_shows_answer_citations_and_verification(app):
    goto(app, "💬 Research Paper Chat")
    app.chat_input[0].set_value("What BLEU score does the Transformer achieve on English-to-German translation?").run()
    assert not app.exception, [e.value for e in app.exception]
    t = text_of(app)
    assert "28.4" in t and "Citations" in t
    assert any("Faithfulness" in m.label for m in app.metric)
    assert any(e.label.startswith("[1]") and "PDF p." in e.label for e in app.expander)          # clickable citation card


def test_chat_off_topic_shows_insufficient_evidence(app):
    goto(app, "💬 Research Paper Chat")
    app.chat_input[0].set_value("What is the best pizza recipe in Naples?").run()
    assert not app.exception
    assert "Insufficient evidence" in text_of(app)


def test_comparison_flow(app):
    goto(app, "⚖️ Multi-Paper Comparison")
    next(b for b in app.button if b.label == "Compare").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.dataframe) >= 1 and "Not reported" in str(app.dataframe[0].value) or app.dataframe[0].value.shape[1] == 4


def test_gap_discovery_flow(app):
    goto(app, "💡 Research Gap Discovery")
    next(b for b in app.button if b.label.startswith("Discover")).click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert "potential" in text_of(app).lower() and "not proof of novelty" in text_of(app).lower()


def test_limitation_flow(app):
    goto(app, "🧱 Research Limitation Analyzer")
    next(b for b in app.button if b.label == "Analyze").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert "Stated limitations" in text_of(app)


def test_figure_table_flow(app):
    goto(app, "🖼️ Figure and Table Analysis")
    app.text_input[0].set_value("What does Table 2 show?").run()
    next(b for b in app.button if b.label == "Answer").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert "Table 2" in text_of(app)


def test_retrieval_explorer_runs_all_stages(app):
    goto(app, "🔎 Hybrid Retrieval Explorer")
    assert len(app.tabs) >= 4 and len(app.dataframe) >= 3


def test_settings_save_persists_and_applies(app, sample_ctx):
    goto(app, "⚙️ Settings")
    next(n for n in app.number_input if n.label == "Max correction retries").set_value(1)     # form values apply on submit
    app.get("form_submit_button")[0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert sample_ctx.db.get_settings()["max_retries"] == 1
    sample_ctx.db.set_settings({"max_retries": 2})            # restore


def test_workspace_switch_is_isolated(app, sample_ctx):
    app.sidebar.selectbox[0].set_value("empty_ws").run()
    goto(app, "📚 My Research Library")
    assert "No papers in this workspace" in text_of(app)


@pytest.mark.skipif(not ocr_available()[0], reason="Tesseract not installed")
def test_scanned_pdf_ocr_end_to_end(sample_ctx):
    """A real paper page rendered to an image-only PDF is OCR'd, indexed, retrievable and cited."""
    src = pymupdf.open(SAMPLES / "bert.pdf")
    scan = pymupdf.open()
    pg = scan.new_page(width=src[3].rect.width, height=src[3].rect.height)
    pg.insert_image(pg.rect, stream=src[3].get_pixmap(dpi=200).tobytes("png"))
    data = scan.tobytes()
    assert sum(len(p.get_text()) for p in pymupdf.open(stream=data, filetype="pdf")) == 0          # truly no text layer
    sample_ctx.db.create_session("OCR", "ocr_ws")
    r = sample_ctx.ingestor.ingest("ocr_ws", "scan.pdf", data)
    assert r.status == "added" and r.paper.ocr_pages == 1
    a = sample_ctx.qa.ask("ocr_ws", "What percentage of tokens does BERT mask?", log_to_db=False)
    assert not a.abstained and "15%" in a.text and a.citations[0].page == 1
    assert "WordPiece" in a.text and "to- kens" not in a.text and "stateoftheart" not in a.text
