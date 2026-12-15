"""Side-by-side comparison of papers. Missing information is reported as 'Not reported', never invented."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from database.models import Paper
from .research_analyzer import ASPECTS, NOT_REPORTED, AspectResult, Finding, ResearchAnalyzer

FIELDS = ["objective", "methodology", "algorithms", "datasets", "metrics", "results", "limitations", "future_work"]

METRIC_VOCAB = [r"BLEU", r"ROUGE(?:-[L12])?", r"F1", r"Exact Match|\bEM\b", r"top-?\d+ (?:retrieval )?accuracy", r"top-?\d+",
                r"accuracy", r"perplexity", r"MRR", r"nDCG", r"\bAUC\b", r"precision", r"recall(?:@\d+)?", r"error rate",
                r"GLUE score", r"Rouge-L", r"BLEU-1", r"MSE", r"RMSE"]
ALGO_VOCAB = [r"[Mm]ulti-?[Hh]ead (?:[Ss]elf-)?[Aa]ttention", r"[Ss]elf-[Aa]ttention", r"[Ss]caled [Dd]ot-[Pp]roduct [Aa]ttention",
              r"Transformer", r"BERT(?:[A-Z]*|-[A-Za-z]+)?", r"BART", r"GPT(?:-\d)?", r"DPR", r"BM25", r"TF-IDF", r"LSTM", r"CNN",
              r"RNN", r"Adam", r"beam search", r"dropout", r"label smoothing", r"softmax", r"dual-?encoder", r"bi-?encoder",
              r"cross-?encoder", r"RAG-(?:Sequence|Token)", r"[Mm]asked (?:LM|language model(?:ing)?)", r"next sentence prediction",
              r"MIPS", r"FAISS", r"positional encoding", r"residual connection", r"layer normalization", r"WordPiece",
              r"byte-pair encoding", r"in-batch negatives", r"contrastive", r"fine-?tuning", r"pre-?training"]
DATASET_PATTERNS = [
    r"(?:trained|evaluated|tested|fine-?tuned|pre-?trained|experiment(?:ed)?s?|results?)\s+(?:was|were|are)?\s*(?:on|using|with)\s+(?:the\s+)?((?:[A-Z][\w\-\.]*|\d{4})(?:[\s\-]+(?:[A-Z][\w\-\.]*|\d{4}|to|and|English|German|French))*)",
    r"\b((?:[A-Z][\w\-]*\s){0,3}[A-Z][\w\-]*)\s+(?:dataset|corpus|benchmark|test set|dev set|task)\b",
    r"\b(WMT\s?\d{4}[\w\s\-]*|SQuAD(?:\s?[\d.]+)?|GLUE|MNLI|SWAG|CoNLL[\- ]?\d{4}|Natural Questions|TriviaQA|WebQuestions|CuratedTREC|Wikipedia|BookCorpus|MS[- ]MARCO|MSMARCO)\b",
]
_BAD_DATASET = {"We", "The", "This", "Our", "In", "For", "Table", "Figure", "Fig", "Section", "Results", "Model", "BLEU", "Adam", "BERT"}


def _uniq(seq):
    seen, out = set(), []
    for x in seq:
        k = x.lower().strip()
        if k and k not in seen:
            seen.add(k); out.append(x.strip())
    return out


def condense(aspect: str, findings: list[Finding]) -> str:
    """Short value for a table cell, built only from text that appears in the evidence (else an excerpt)."""
    text = " ".join(f.text for f in findings)
    if aspect == "metrics":
        found = _uniq(m.group(0) for p in METRIC_VOCAB for m in re.finditer(p, text, re.I if p.islower() or p.startswith("top") else 0))
        if found:
            return ", ".join(found[:8])
    if aspect == "algorithms":
        found = _uniq(m.group(0) for p in ALGO_VOCAB for m in re.finditer(p, text))
        if found:
            return ", ".join(found[:8])
    if aspect == "datasets":
        found = []
        for p in DATASET_PATTERNS:
            for m in re.finditer(p, text):
                v = re.sub(r"\s+", " ", m.group(1)).strip(" .,;:")
                if len(v) > 2 and v.split()[0] not in _BAD_DATASET and len(v.split()) <= 6:
                    found.append(v)
        found = _uniq(found)
        if found:
            return ", ".join(found[:6])
    first = findings[0].text
    return (first[:260] + "…") if len(first) > 260 else first


@dataclass
class Cell:
    value: str
    findings: list[Finding] = field(default_factory=list)
    status: str = "found"

    @property
    def pages(self) -> str:
        return ", ".join(f"p.{p}" for p in sorted({f.page for f in self.findings}))


class PaperComparator:
    def __init__(self, analyzer: ResearchAnalyzer):
        self.analyzer = analyzer

    def compare(self, sid: str, papers: list[Paper], fields: list[str] | None = None) -> dict[str, dict[int, Cell]]:
        fields = fields or FIELDS
        table: dict[str, dict[int, Cell]] = {f: {} for f in fields}
        for p in papers:
            for f in fields:
                r: AspectResult = self.analyzer.extract(sid, p, f, max_items=3)
                table[f][p.id] = Cell(condense(f, r.findings), r.findings) if r.found else Cell(NOT_REPORTED, [], "not reported")
        return table

    @staticmethod
    def to_dataframe(table: dict[str, dict[int, Cell]], papers: list[Paper], with_pages: bool = True) -> pd.DataFrame:
        rows = {}
        for f, cells in table.items():
            label = ASPECTS[f]["label"]
            rows[label] = {p.title[:48]: (c.value + (f"  [{c.pages}]" if with_pages and c.pages else ""))
                           for p in papers for c in [cells[p.id]]}
        return pd.DataFrame(rows).T
