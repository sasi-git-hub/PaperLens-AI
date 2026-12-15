import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings                       # noqa: E402
from backend.services import AppContext           # noqa: E402
from tests.helpers import paper_a, paper_b        # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_papers"


@pytest.fixture(scope="session")
def ctx(tmp_path_factory):
    s = Settings()
    s.llm_provider = "extractive"                  # deterministic; LLM-specific paths are tested with fakes
    c = AppContext(tmp_path_factory.mktemp("db") / "t.sqlite", s)
    for name, data in (("paper_a.pdf", paper_a()), ("paper_b.pdf", paper_b())):
        r = c.ingestor.ingest("default", name, data)
        assert r.status == "added", r.message
    c.retriever.ensure_index("default")
    return c


@pytest.fixture(scope="session")
def papers(ctx):
    return {Path(p.filename).stem: p for p in ctx.db.list_papers("default")}


@pytest.fixture(scope="session")
def sample_ctx(tmp_path_factory):
    """Context with the four real arXiv sample papers (skipped if the PDFs are absent)."""
    if not (SAMPLES / "attention.pdf").exists():
        pytest.skip("sample PDFs not downloaded")
    s = Settings()
    s.llm_provider = "extractive"
    c = AppContext(tmp_path_factory.mktemp("sdb") / "s.sqlite", s)
    for n in ("attention", "bert", "rag", "dpr"):
        r = c.ingestor.ingest("default", f"{n}.pdf", (SAMPLES / f"{n}.pdf").read_bytes())
        assert r.status == "added", r.message
    c.retriever.ensure_index("default")
    return c
