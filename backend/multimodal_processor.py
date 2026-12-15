"""Table / figure Q&A. Tables are answered from extracted structure; figures from captions + the text that discusses
them, plus a vision-language model only if one is configured. Unreliable cases are disclosed, never guessed."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from database.models import Chunk
from .llm_generator import GenerationError
from .textutils import split_sentences, tokenize

log = logging.getLogger(__name__)
_REF = re.compile(r"\b(table|figure|fig\.?)\s*(\d+)\b", re.I)


@dataclass
class VisualAnswer:
    answer: str
    visual: Chunk | None
    related_text: list[Chunk] = field(default_factory=list)
    method: str = ""
    limitation: str = ""
    image_path: str | None = None
    table_markdown: str = ""


class MultimodalProcessor:
    def __init__(self, db, retriever, generator):
        self.db, self.retriever, self.generator = db, retriever, generator

    def list_visuals(self, sid: str, paper_ids: list[int] | None = None, kind: str | None = None) -> list[Chunk]:
        return self.db.get_chunks(sid, paper_ids, [kind] if kind else ["table", "figure"])

    def _resolve(self, sid: str, question: str, paper_ids):
        m = _REF.search(question)
        visuals = self.list_visuals(sid, paper_ids)
        if m:
            kind = "table" if m.group(1).lower() == "table" else "figure"
            label = f"{kind.title()} {m.group(2)}"
            matches = [v for v in visuals if v.kind == kind and v.meta.get("label", "").lower() == label.lower()]
            if matches:
                return matches
        res = self.retriever.retrieve(sid, question, paper_ids, mode="hybrid", rerank=True, final_k=3, kinds=("table", "figure"))
        return [h.chunk for h in res.hits[:1]]

    def related_text(self, sid: str, visual: Chunk, limit: int = 3) -> list[Chunk]:
        """Body-text passages of the same paper that mention the table/figure by its label."""
        label = visual.meta.get("label", "")
        m = _REF.search(label)
        if not m:
            return []
        rx = re.compile(rf"\b{'Table' if visual.kind == 'table' else r'(?:Figure|Fig\.?)'}\s*{m.group(2)}\b", re.I)
        out = [c for c in self.db.get_chunks(sid, [visual.paper_id], ["text"]) if rx.search(c.text)]
        return out[:limit]

    def answer(self, sid: str, question: str, paper_ids: list[int] | None = None, visual_id: int | None = None) -> VisualAnswer:
        v = self.db.get_chunk(visual_id) if visual_id else None
        if v is None:
            cands = self._resolve(sid, question, paper_ids)
            if not cands:
                return VisualAnswer("No table or figure was found for this question in the selected papers.", None,
                                    method="none", limitation="No extracted visuals matched.")
            v = cands[0]
        rel = self.related_text(sid, v)
        return self._answer_table(question, v, rel) if v.kind == "table" else self._answer_figure(question, v, rel)

    # ------------------------------------------------------------------ tables
    def _answer_table(self, question, v: Chunk, rel) -> VisualAnswer:
        md = v.meta.get("markdown", "")
        cap = v.meta.get("caption", "")
        if not v.meta.get("structured") or not md:
            ctx = " ".join(c.text for c in rel[:2])
            return VisualAnswer(f"{v.meta.get('label')}: {cap}\n\nThe table's cell structure could not be extracted from this PDF, "
                                "so I cannot read individual values from it." + (f"\n\nText that discusses it: {ctx[:600]}" if ctx else ""),
                                v, rel, "caption + discussion text", "Table structure not extracted (layout without detectable ruling).", None, "")
        warn = ("Table inferred from page layout (not a ruled grid); cell values may be misaligned — verify against the PDF."
                if v.meta.get("extractor") == "pdfplumber" else "")
        if self.generator.has_strong:
            try:
                raw = self.generator.complete(
                    "Answer the question using ONLY the table below. If the table does not contain the answer, say so. "
                    "Quote the exact cell values. Be brief.",
                    f"Caption: {cap}\n\nTable:\n{md}\n\nQuestion: {question}", 400)
                return VisualAnswer(raw, v, rel, f"LLM reading of extracted table ({self.generator.active})",
                                    warn or "Cell extraction can be imperfect for complex layouts; check against the PDF page.", None, md)
            except GenerationError as e:
                log.warning("table QA via LLM failed: %s", e)
        rows = md.splitlines()
        q = set(tokenize(question))
        header, body = rows[:2], rows[2:]
        scored = sorted(body, key=lambda r: -len(q & set(tokenize(r))))
        top = [r for r in scored[:3] if q & set(tokenize(r))]
        ans = (f"{v.meta.get('label')}: {cap}\n\nMost relevant row(s):\n" + "\n".join(header + top)) if top else \
              f"{v.meta.get('label')}: {cap}\n\nNo row of the table matches the question terms; the full table is shown below."
        return VisualAnswer(ans, v, rel, "keyword row matching (no LLM available)",
                            (warn + " " if warn else "") + "Without an LLM the system shows matching rows instead of interpreting the table.", None, md)

    # ------------------------------------------------------------------ figures
    def _answer_figure(self, question, v: Chunk, rel) -> VisualAnswer:
        cap = v.meta.get("caption", v.text)
        img = v.meta.get("image_path")
        ctx = "\n".join(f"(p.{c.page}) {c.text}" for c in rel)
        provider, _ = self.generator.resolve()
        if provider.vision and img and Path(img).exists() and provider.strong:
            try:
                raw = provider.complete(
                    "You answer questions about a figure from a research paper. Use the image, its caption and the paper text. "
                    "If something is not legible or not determinable, say so; do not guess values.",
                    f"Caption: {cap}\n\nText discussing the figure:\n{ctx or '(none found)'}\n\nQuestion: {question}", 500, [Path(img)])
                return VisualAnswer(raw, v, rel, f"vision-language model ({provider.name})",
                                    "Vision-model output is not claim-verified; confirm against the figure.", img, "")
            except GenerationError as e:
                log.warning("vision QA failed: %s", e)
        why = "no vision-language model is configured (set ANTHROPIC_API_KEY or an OpenAI-compatible vision model)" \
            if not provider.vision else "the figure image could not be extracted"
        q = set(tokenize(question))
        sents = [s for c in rel for s in split_sentences(c.text) if re.search(r"fig", s, re.I)]
        sents = sorted(sents, key=lambda s: -len(q & set(tokenize(s))))[:3]
        ans = (f"**{v.meta.get('label')}** — {cap}\n\n" +
               (("What the paper's text says about it:\n" + "\n".join(f"- {s}" for s in sents)) if sents else
                "The paper text does not discuss this figure in a way I can quote.") +
               f"\n\n⚠️ I cannot interpret the figure's visual content because {why}.")
        return VisualAnswer(ans, v, rel, "caption + referencing text", f"Visual content not interpreted: {why}.", img, "")
