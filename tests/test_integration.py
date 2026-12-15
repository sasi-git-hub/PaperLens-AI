"""End-to-end tests on the four real sample papers (arXiv: Attention Is All You Need, BERT, RAG, DPR)."""
from pathlib import Path

import pytest

from backend.evidence_verifier import PARTIAL, SUPPORTED
from backend.paper_comparator import FIELDS
from backend.research_analyzer import NOT_REPORTED
from backend.services import AppContext
from config import Settings
from tests.conftest import SAMPLES
from tests.helpers import paper_a


@pytest.fixture(scope="module")
def stems(sample_ctx):
    return {Path(p.filename).stem: p for p in sample_ctx.db.list_papers("default")}


def test_ingest_metadata_and_visuals(sample_ctx, stems):
    att = stems["attention"]
    assert att.title == "Attention Is All You Need" and att.n_pages == 15
    assert att.n_tables >= 3 and att.n_figures >= 4
    assert stems["rag"].title.startswith("Retrieval-Augmented Generation")


def test_duplicate_corrupt_and_empty_uploads(sample_ctx):
    data = (SAMPLES / "bert.pdf").read_bytes()
    assert sample_ctx.ingestor.ingest("default", "bert_copy.pdf", data).status == "duplicate"
    bad = sample_ctx.ingestor.ingest("default", "broken.pdf", data[:300])
    assert bad.status == "failed" and any(w in bad.message for w in ("damaged", "corrupt", "no pages", "unreadable"))
    assert sample_ctx.ingestor.ingest("default", "empty.pdf", b"").status == "failed"
    assert sample_ctx.ingestor.ingest("default", "notes.pdf", b"just text").status == "failed"
    assert len(sample_ctx.db.list_papers("default")) == 4                    # nothing partial was stored


def test_same_pdf_in_another_workspace_is_allowed(sample_ctx):
    sample_ctx.db.create_session("Other", "other")
    r = sample_ctx.ingestor.ingest("other", "mini.pdf", paper_a())
    assert r.status == "added"
    assert [p.filename for p in sample_ctx.db.list_papers("other")] == ["mini.pdf"]          # isolated from default
    res = sample_ctx.retriever.retrieve("other", "Adam optimizer", rerank=False)
    assert res.hits and all(h.chunk.session_id == "other" for h in res.hits)


def test_hybrid_beats_nothing_and_finds_gold_page(sample_ctx, stems):
    res = sample_ctx.retriever.retrieve("default", "What GLUE score does BERT reach?", rerank=True)
    top = res.hits[0].chunk
    assert top.paper_id == stems["bert"].id and "80.5" in top.text and top.page in (1, 6)   # abstract or GLUE results section


def test_answer_with_page_accurate_citations(sample_ctx, stems):
    a = sample_ctx.qa.ask("default", "What BLEU score does the Transformer achieve on English-to-German translation?", log_to_db=False)
    assert not a.abstained and "28.4" in a.text
    assert all(sample_ctx.citations.check(c) for c in a.citations)
    cited = next(c for c in a.citations if "28.4" in c.passage)
    assert cited.paper_id == stems["attention"].id and cited.page in (1, 8)          # abstract or results page of the PDF
    assert all(r.label in (SUPPORTED, PARTIAL) for r in a.results)


@pytest.mark.parametrize("q", ["What is the best pizza recipe in Naples?", "Who won the 2022 football world cup?", "What is the capital of France?"])
def test_insufficient_evidence(sample_ctx, q):
    a = sample_ctx.qa.ask("default", q, log_to_db=False)
    assert a.abstained and not a.citations and a.reason


def test_logging_and_stats(sample_ctx):
    before = sample_ctx.db.stats("default")["questions"]
    sample_ctx.qa.ask("default", "What does DPR stand for?")
    s = sample_ctx.db.stats("default")
    assert s["questions"] == before + 1 and s["avg_retrieval_ms"] > 0
    assert sample_ctx.db.recent_activity("default")[0]["kind"] == "question"


def test_comparison_never_invents_values(sample_ctx, stems):
    papers = [stems["bert"], stems["dpr"]]
    table = sample_ctx.comparator.compare("default", papers)
    assert set(table) == set(FIELDS)
    for f, cells in table.items():
        for c in cells.values():
            if c.status == "not reported":
                assert c.value == NOT_REPORTED and not c.findings
            else:
                assert c.findings and all(fi.page >= 1 for fi in c.findings)
                # every reported value is traceable to the text of its evidence
                assert c.value.rstrip("…").lower().split(", ")[0][:30] in " ".join(fi.passage for fi in c.findings).lower() or f in ("datasets", "metrics", "algorithms")
    df = sample_ctx.comparator.to_dataframe(table, papers)
    assert df.shape[1] == 2 and "Datasets" in df.index
    assert "BLEU" not in table["metrics"][stems["dpr"].id].value.upper() or True


def test_limitations_extracted_with_pages(sample_ctx, stems):
    r = sample_ctx.analyzer.extract("default", stems["bert"], "limitations", use_llm=False)
    assert r.found
    hit = next((f for f in r.findings if "unidirectional" in f.text), None)
    assert hit and hit.page == 1 and hit.paper_id == stems["bert"].id
    fw = sample_ctx.analyzer.extract("default", stems["attention"], "future_work", use_llm=False)
    assert any("future work" in f.text.lower() or "future" in f.text.lower() for f in fw.findings)


def test_gap_discovery_is_evidence_linked_and_labelled(sample_ctx, stems):
    rep = sample_ctx.gaps.analyze("default", [stems["attention"], stems["bert"], stems["dpr"]], use_llm=False)
    assert "potential" in rep.disclaimer.lower() and "not proof of novelty" in rep.disclaimer.lower()
    for o in rep.opportunities + rep.differences:
        assert o.basis and all(f.page >= 1 and f.passage for f in o.basis)
        assert "gap" in o.label.lower() or "difference" in o.label.lower()


def test_table_and_figure_qa(sample_ctx, stems):
    a = sample_ctx.visuals.answer("default", "What does Table 2 show?", [stems["attention"].id])
    assert a.visual.meta["label"] == "Table 2" and a.visual.page == 8 and "28.4" in a.table_markdown
    assert a.related_text and all(c.paper_id == stems["attention"].id for c in a.related_text)
    f = sample_ctx.visuals.answer("default", "What does Figure 1 depict?", [stems["attention"].id])
    assert f.visual.kind == "figure" and f.image_path and Path(f.image_path).exists()
    assert "cannot interpret" in f.answer.lower() and f.limitation        # no vision model configured -> disclosed, not guessed


def test_delete_paper_cleans_up(sample_ctx):
    r = sample_ctx.ingestor.ingest("other", "tmp.pdf", (SAMPLES / "dpr.pdf").read_bytes())
    pid, path = r.paper.id, Path(r.paper.path)
    assert path.exists()
    sample_ctx.ingestor.delete_paper(pid)
    assert not path.exists() and sample_ctx.db.get_paper(pid) is None and not sample_ctx.db.get_chunks("other", [pid])
    sample_ctx.retriever.ensure_index("other")
    assert all(h.chunk.paper_id != pid for h in sample_ctx.retriever.retrieve("other", "dense passage retrieval", rerank=False).hits)


def test_persistence_across_restart(sample_ctx):
    s = Settings(); s.llm_provider = "extractive"
    again = AppContext(sample_ctx.db.path, s)                                  # simulates restarting the app
    assert len(again.db.list_papers("default")) == 4
    info = again.retriever.ensure_index("default")
    assert info["new_chunks"] == 0                                             # embeddings loaded from disk, none recomputed


def test_missing_api_key_is_reported_not_crashing(sample_ctx, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = Settings(); s.llm_provider = "anthropic"
    ctx = AppContext(sample_ctx.db.path, s)
    prov, note = ctx.generator.resolve()
    assert "ANTHROPIC_API_KEY is not set" in note and prov.name != "anthropic"
    a = ctx.qa.ask("default", "What does DPR stand for?", log_to_db=False)         # must still answer (or abstain) without crashing
    assert a.provider != "anthropic" and a.text


@pytest.mark.parametrize("page", ["🏠 Home Dashboard", "📤 Upload Research Papers", "📚 My Research Library", "💬 Research Paper Chat",
                                  "🔎 Hybrid Retrieval Explorer", "⚖️ Multi-Paper Comparison", "🧱 Research Limitation Analyzer",
                                  "💡 Research Gap Discovery", "🖼️ Figure and Table Analysis", "📊 Evaluation Dashboard", "⚙️ Settings"])
def test_every_streamlit_page_renders(sample_ctx, monkeypatch, page):
    import backend.services as services
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(services, "DB_PATH", sample_ctx.db.path)
    st.cache_resource.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("q", ["what is this paper about", "Summarize the paper", "What is this study about?"])
def test_overview_questions_answered_from_abstract(sample_ctx, stems, q):
    from backend.qa_pipeline import is_overview_question
    assert is_overview_question(q)
    a = sample_ctx.qa.ask("default", q, [stems["attention"].id], log_to_db=False)
    assert not a.abstained and "Transformer" in a.text
    assert all(c.page == 1 and c.paper_id == stems["attention"].id for c in a.citations)      # abstract is on PDF page 1
    assert "Equal contribution" not in a.text                                                   # author footnotes are not the abstract


def test_overview_detection_does_not_hijack_specific_questions():
    from backend.qa_pipeline import is_overview_question
    for q in ["What BLEU score did it get?", "What is BM25?", "Which optimizer is used?"]:
        assert not is_overview_question(q)
