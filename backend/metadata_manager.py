"""Ingestion service: validate -> de-duplicate -> persist file -> parse -> chunk -> store metadata."""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from config import STORAGE_DIR, Settings
from database.db_manager import Database
from database.models import Paper
from .chunking import chunk_document
from .pdf_processor import PDFError, parse_pdf, validate_pdf

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    filename: str
    status: str                 # added | duplicate | failed
    message: str
    paper: Paper | None = None
    warnings: list[str] | None = None
    seconds: float = 0.0


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


class MetadataManager:
    def __init__(self, db: Database, settings: Settings):
        self.db, self.settings = db, settings

    def ingest(self, session_id: str, filename: str, data: bytes) -> IngestResult:
        import time
        t0 = time.time()
        try:
            validate_pdf(data, filename)
        except PDFError as e:
            return IngestResult(filename, "failed", str(e))
        digest = sha256(data)
        dup = self.db.find_paper_by_hash(session_id, digest)
        if dup:
            return IngestResult(filename, "duplicate", f"Already uploaded as '{dup.title}'.", dup)
        dest_dir = STORAGE_DIR / "pdfs" / session_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{digest[:16]}.pdf"
        dest.write_bytes(data)
        assets = STORAGE_DIR / "assets" / session_id / digest[:16]
        try:
            parsed = parse_pdf(dest, assets)
        except PDFError as e:
            dest.unlink(missing_ok=True)
            return IngestResult(filename, "failed", str(e))
        except Exception as e:
            log.exception("unexpected parse failure for %s", filename)
            dest.unlink(missing_ok=True)
            return IngestResult(filename, "failed", f"Unexpected error while parsing: {e}")

        same_title = [p for p in self.db.list_papers(session_id) if norm_title(p.title) == norm_title(parsed.title)]
        if same_title:                                          # different bytes, same paper (e.g. another arXiv version)
            parsed.warnings.append(f"A paper with the same title already exists ('{same_title[0].title}'); indexed as a separate version.")
        paper = Paper(0, session_id, parsed.title, filename, digest, parsed.n_pages, parsed.authors, parsed.abstract,
                      parsed.year, parsed.ocr_pages, len(parsed.tables), len(parsed.figures), str(dest))
        pid = self.db.add_paper(paper)
        rows = chunk_document(parsed, pid, session_id, self.settings.chunk_words, self.settings.chunk_overlap)
        if not rows:
            self.delete_paper(pid)
            return IngestResult(filename, "failed", "The PDF contained no indexable text.")
        self.db.add_chunks(rows)
        paper.id = pid
        self.db.log_activity(session_id, "upload", f"{parsed.title} ({parsed.n_pages} pages, {len(rows)} chunks)")
        return IngestResult(filename, "added", f"Indexed {len(rows)} passages from {parsed.n_pages} pages.",
                            self.db.get_paper(pid), parsed.warnings, time.time() - t0)

    def delete_paper(self, paper_id: int) -> None:
        p = self.db.get_paper(paper_id)
        path = self.db.delete_paper(paper_id)
        if path:
            Path(path).unlink(missing_ok=True)
        if p:
            shutil.rmtree(STORAGE_DIR / "assets" / p.session_id / Path(p.path).stem, ignore_errors=True)
            self.db.log_activity(p.session_id, "delete", p.title)
