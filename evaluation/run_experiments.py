"""Reproducible experiment CLI.

  python -m evaluation.run_experiments --papers data/sample_papers --provider local

Indexes the PDFs in a fresh temporary workspace, runs experiments A-E on the benchmark and writes
evaluation/results/run_<timestamp>.json (+ latest.json / latest.md). All numbers in the report come from these files.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services import AppContext          # noqa: E402
from config import RESULTS_DIR, Settings         # noqa: E402
from evaluation.experiment_runner import results_markdown, run_experiments, save_results   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="data/sample_papers")
    ap.add_argument("--benchmark", default=None)
    ap.add_argument("--provider", default="local", help="auto|anthropic|openai|ollama|local|extractive")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--experiments", default="A,B,C,D,E")
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--tag", default=None, help="save as <tag>.json without touching latest.json/latest.md (e.g. a clean latency pass)")
    a = ap.parse_args()

    s = Settings(); s.llm_provider = a.provider
    ctx = AppContext(Path(tempfile.mkdtemp()) / "eval.sqlite", s)
    sid = "eval"
    ctx.db.create_session("Evaluation", sid)
    t0 = time.perf_counter()
    for pdf in sorted(Path(a.papers).glob("*.pdf")):
        r = ctx.ingestor.ingest(sid, pdf.name, pdf.read_bytes())
        print(f"{r.status:9} {pdf.name}: {r.message}", flush=True)
    parse_s = time.perf_counter() - t0
    t0 = time.perf_counter(); ctx.retriever.ensure_index(sid); index_s = time.perf_counter() - t0
    prov, note = ctx.generator.resolve()
    print(f"provider={prov.name} {note}\nparse+chunk {parse_s:.1f}s, embed+index {index_s:.1f}s", flush=True)
    res = run_experiments(ctx, sid, a.benchmark, a.k, not a.include_unverified, a.experiments.split(","),
                          lambda f, m: print(f"  {f:5.0%} {m}", flush=True), a.max_questions)
    res["meta"]["indexing"].update(parse_and_chunk_s=round(parse_s, 2), initial_embed_and_index_s=round(index_s, 2))
    path = save_results(res, f"{a.tag}.json" if a.tag else None, update_latest=not a.tag)
    if not a.tag:
        (RESULTS_DIR / "latest.md").write_text(results_markdown(res))
    print(f"\nsaved {path}\n"); print(results_markdown(res))


if __name__ == "__main__":
    main()
