"""Page-accurate citations built from the evidence that actually supports each claim."""
from __future__ import annotations

from dataclasses import dataclass

from database.db_manager import Database
from .evidence_verifier import PARTIAL, SUPPORTED, UNVERIFIED, ClaimResult


@dataclass
class Citation:
    n: int
    chunk_id: int
    paper_id: int
    title: str
    page: int                 # physical PDF page (1-based): what a PDF viewer shows
    page_label: str           # printed label if the PDF defines one (e.g. "iv", "123")
    section: str
    kind: str
    passage: str
    snippet: str
    score: float

    def reference(self) -> str:
        lab = f" (printed page {self.page_label})" if self.page_label and self.page_label != str(self.page) else ""
        return f"{self.title} — PDF p.{self.page}{lab}, {self.section}"


class CitationManager:
    def __init__(self, db: Database):
        self.db = db

    def build(self, results: list[ClaimResult], min_score: float = 0.0, per_claim: int = 2):
        """Returns (citations, {claim_index: [n,...]}). Only evidence that supports the claim is cited."""
        cites: dict[tuple, Citation] = {}
        mapping: dict[int, list[int]] = {}
        for ci, r in enumerate(results):
            if r.label not in (SUPPORTED, PARTIAL, UNVERIFIED):
                continue
            ns = []
            for ev in r.evidence[:per_claim]:
                if r.label != UNVERIFIED and ev.score < min_score:
                    continue
                c = ev.chunk
                key = (c.paper_id, c.page, ev.snippet)           # overlapping windows may repeat the same sentence
                if key not in cites:
                    cites[key] = Citation(len(cites) + 1, c.id, c.paper_id, c.title, c.page, c.page_label, c.section,
                                          c.kind, c.text, ev.snippet, ev.score)
                if cites[key].n not in ns:
                    ns.append(cites[key].n)
            mapping[ci] = ns
        return list(cites.values()), mapping

    def check(self, cite: Citation) -> bool:
        """Audit a citation against the database: chunk exists, page matches, snippet is verbatim in the passage."""
        c = self.db.get_chunk(cite.chunk_id)
        ws = lambda t: " ".join(t.split())                 # PDF text has hard line breaks; snippets are whitespace-normalised
        return bool(c and c.page == cite.page and c.paper_id == cite.paper_id and ws(cite.snippet) in ws(c.text))

    @staticmethod
    def render(results: list[ClaimResult], mapping: dict[int, list[int]]) -> str:
        parts = {"stated": [], "inferred": []}
        for i, r in enumerate(results):
            tag = " *(partially supported)*" if r.label == PARTIAL else ""
            refs = "".join(f"[{n}]" for n in mapping.get(i, []))
            parts[r.claim.kind].append(f"- {r.claim.text} {refs}{tag}".replace("  ", " "))
        out = []
        if parts["stated"]:
            out.append("**Stated in the papers**\n" + "\n".join(parts["stated"]))
        if parts["inferred"]:
            out.append("**Inferred (not stated verbatim — treat with care)**\n" + "\n".join(parts["inferred"]))
        return "\n\n".join(out)
