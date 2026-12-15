"""Benchmark data: schema, validation against the indexed papers, and a human-in-the-loop candidate generator.

Entry schema
  id, paper (file stem, e.g. "attention" -- or "" for unanswerable), question, reference_answer,
  answer_keywords [str]   facts that a correct answer must contain
  evidence_phrases [str]  verbatim phrases from the PDF text marking a relevant passage (judged by string match)
  evidence_pages [int]    PDF pages where that evidence is
  answerable bool, verified bool, verified_by str
"""
from __future__ import annotations

import json
from pathlib import Path

from config import DATA_DIR
from backend.research_analyzer import ASPECTS
from .answer_metrics import norm

BENCH_DIR = DATA_DIR / "benchmark"
BENCH_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_BENCH = BENCH_DIR / "benchmark.json"
CANDIDATES = BENCH_DIR / "candidates.json"


def load_benchmark(path: str | Path = DEFAULT_BENCH, only_verified: bool = True) -> list[dict]:
    entries = json.loads(Path(path).read_text())
    return [e for e in entries if e.get("verified")] if only_verified else entries


def save_benchmark(entries: list[dict], path: str | Path = DEFAULT_BENCH) -> None:
    Path(path).write_text(json.dumps(entries, indent=2, ensure_ascii=False))


def validate_entries(entries: list[dict], papers_by_stem: dict[str, str]) -> list[dict]:
    """papers_by_stem maps paper key -> full extracted text. Adds `evidence_found` and `keywords_found` flags so a
    human can quickly see which gold annotations are NOT actually present in the PDF."""
    out = []
    for e in entries:
        e = dict(e)
        if e.get("answerable", True):
            text = norm(papers_by_stem.get(e["paper"], ""))
            e["evidence_found"] = all(norm(p) in text for p in e.get("evidence_phrases", [])) and bool(e.get("evidence_phrases"))
            e["keywords_found"] = all(norm(k) in text for k in e.get("answer_keywords", []))
        else:
            e["evidence_found"] = e["keywords_found"] = True
        out.append(e)
    return out


def generate_candidates(ctx, sid: str, key_of_paper: dict[int, str], aspects=("objective", "methodology", "datasets",
                        "metrics", "results", "limitations", "future_work")) -> list[dict]:
    """Draft Q/A pairs from the papers' own sentences. They are *candidates only* (verified=False): a human must
    confirm the question is sensible, the reference answer correct, and fix keywords before they count."""
    cands = []
    for p in ctx.db.list_papers(sid):
        for a in aspects:
            res = ctx.analyzer.extract(sid, p, a, max_items=1, use_llm=False)
            if not res.found:
                continue
            f = res.findings[0]
            cands.append(dict(
                id=f"{key_of_paper.get(p.id, p.id)}-{a}", paper=key_of_paper.get(p.id, str(p.id)),
                question=f"What does the paper “{p.title[:60]}” report about its {ASPECTS[a]['label'].lower()}?",
                reference_answer=f.text, answer_keywords=[], evidence_phrases=[f.text[:90]], evidence_pages=[f.page],
                answerable=True, verified=False, verified_by=""))
    CANDIDATES.write_text(json.dumps(cands, indent=2, ensure_ascii=False))
    return cands
