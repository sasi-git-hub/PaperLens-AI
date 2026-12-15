"""Plain dataclasses mirrored by the SQLite tables."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Session:
    id: str
    name: str
    created_at: str = ""


@dataclass
class Paper:
    id: int
    session_id: str
    title: str
    filename: str
    sha256: str
    n_pages: int
    authors: str = ""
    abstract: str = ""
    year: str = ""
    ocr_pages: int = 0
    n_tables: int = 0
    n_figures: int = 0
    path: str = ""
    created_at: str = ""


@dataclass
class Chunk:
    id: int
    paper_id: int
    session_id: str
    page: int                 # physical (1-based) page of the PDF file
    page_label: str           # printed page label if the PDF defines one, else str(page)
    section: str
    kind: str                 # text | table | figure
    text: str
    idx: int = 0
    meta: dict = field(default_factory=dict)
    title: str = ""           # joined from papers for convenience
