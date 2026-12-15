"""Central configuration. Secrets only ever come from environment variables / .env (never hardcoded)."""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, fields
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
# On hosts with an attached persistent volume, set PAPERLENS_DATA_DIR to its mount
# point so uploaded PDFs, indexes, logs, and the SQLite database survive deploys.
PERSIST_DIR = Path(os.getenv("PAPERLENS_DATA_DIR", ROOT))
STORAGE_DIR = Path(os.getenv("PAPERLENS_STORAGE_DIR", PERSIST_DIR / "storage"))
VECTOR_DIR = Path(os.getenv("PAPERLENS_VECTOR_DIR", PERSIST_DIR / "vector_store"))
LOG_DIR = Path(os.getenv("PAPERLENS_LOG_DIR", PERSIST_DIR / "logs"))
RESULTS_DIR = Path(os.getenv("PAPERLENS_RESULTS_DIR", ROOT / "evaluation" / "results"))
DB_PATH = Path(os.getenv("PAPERLENS_DB", PERSIST_DIR / "storage" / "paperlens.sqlite"))
for _d in (DATA_DIR, STORAGE_DIR, VECTOR_DIR, LOG_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))


def setup_logging() -> None:
    root = logging.getLogger()
    if any(getattr(h, "_paperlens", False) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = RotatingFileHandler(LOG_DIR / "paperlens.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    sh = logging.StreamHandler()
    for h in (fh, sh):
        h.setFormatter(fmt); h._paperlens = True; root.addHandler(h)
    for noisy in ("httpx", "urllib3", "sentence_transformers", "pdfminer", "PIL", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@dataclass
class Settings:
    # models
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli_model: str = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
    local_llm_model: str = os.getenv("LOCAL_LLM_MODEL", "google/flan-t5-base")
    # LLM provider: auto | anthropic | openai | ollama | local | extractive
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
    # chunking
    chunk_words: int = 170
    chunk_overlap: int = 30
    # retrieval
    bm25_k: int = 30
    dense_k: int = 30
    rrf_k: int = 60
    rrf_weight_bm25: float = 1.0
    rrf_weight_dense: float = 1.0
    final_k: int = 5
    use_reranker: bool = True
    # verification / generation
    support_threshold: float = 0.60       # >= : Supported
    partial_threshold: float = 0.35       # >= : Partially supported
    max_retries: int = 2
    min_evidence_score: float = 0.005     # best reranker relevance below this => insufficient evidence
    min_query_coverage: float = 0.25      # weak-evidence rule: best relevance < weak_relevance AND coverage below this
    weak_relevance: float = 0.03
    min_claim_relevance: float = 0.01     # claims whose relevance to the question is lower are dropped

    def to_dict(self) -> dict:
        return asdict(self)


def secret(name: str) -> str | None:
    """Read an API key from the environment at call time."""
    v = os.getenv(name)
    return v.strip() if v and v.strip() else None


def settings_from_dict(d: dict | None) -> Settings:
    s = Settings()
    for f in fields(Settings):
        if d and f.name in d:
            try:
                setattr(s, f.name, type(getattr(s, f.name))(d[f.name]))
            except (TypeError, ValueError):
                pass
    return s
