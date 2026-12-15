"""Runs experiments A-E on the benchmark and saves real, reproducible outputs (never hand-edited numbers)."""
from __future__ import annotations

import json
import platform
import resource
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.claim_extractor import extract_claims
from backend.evidence_verifier import UNSUPPORTED
from backend.hybrid_retriever import Hit
from config import RESULTS_DIR
from . import answer_metrics as am
from . import citation_metrics as cm
from . import retrieval_metrics as rm
from .benchmark import load_benchmark, validate_entries

EXPERIMENTS = {
    "A": dict(name="Dense vector-only RAG", mode="dense", rerank=False, verify=False),
    "B": dict(name="BM25-only RAG", mode="bm25", rerank=False, verify=False),
    "C": dict(name="Hybrid BM25 + dense (RRF)", mode="hybrid", rerank=False, verify=False),
    "D": dict(name="Hybrid + cross-encoder rerank", mode="hybrid", rerank=True, verify=False),
    "E": dict(name="Proposed: hybrid + rerank + verification + hallucination-aware generation", mode="hybrid", rerank=True, verify=True),
}


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def _paper_keys(ctx, sid) -> dict[int, str]:
    """paper id -> file stem (matches the benchmark's `paper` field)."""
    return {p.id: Path(p.filename).stem for p in ctx.db.list_papers(sid)}


def run_experiments(ctx, sid: str, bench_path=None, k: int = 5, only_verified: bool = True, experiments=None,
                    progress=None, max_questions: int | None = None) -> dict:
    keys = _paper_keys(ctx, sid)
    chunks = ctx.db.get_chunks(sid)
    full_text = {}
    for c in chunks:
        full_text.setdefault(keys[c.paper_id], []).append(c.text)
    full_text = {k_: " ".join(v) for k_, v in full_text.items()}
    entries = load_benchmark(bench_path, only_verified) if bench_path else load_benchmark(only_verified=only_verified)
    entries = validate_entries(entries, full_text)
    bad = [e["id"] for e in entries if not (e["evidence_found"] and e["keywords_found"])]
    entries = [e for e in entries if e["id"] not in bad]
    if max_questions:
        entries = entries[:max_questions]
    corpus_text = " ".join(full_text.values())
    gold_chunks = {e["id"]: [c for c in chunks if keys[c.paper_id] == e["paper"]
                             and any(am.norm(p) in am.norm(c.text) for p in e["evidence_phrases"])]
                   for e in entries if e.get("answerable", True)}

    # indexing time: measured on a clean rebuild of embeddings + BM25 (not cached)
    from backend.bm25_retriever import BM25Retriever
    from backend.bm25_retriever import index_text
    t = time.perf_counter(); BM25Retriever(chunks); bm25_s = time.perf_counter() - t
    t = time.perf_counter(); ctx.retriever.embedder.encode([index_text(c) for c in chunks]); emb_s = time.perf_counter() - t
    indexing = {"bm25_s": round(bm25_s, 3), "embedding_s": round(emb_s, 3), "n_chunks": len(chunks),
                "chunks_per_s": round(len(chunks) / max(emb_s, 1e-9), 1)}

    exps = {k_: v for k_, v in EXPERIMENTS.items() if not experiments or k_ in experiments}
    out = {"meta": dict(created=datetime.now().isoformat(timespec="seconds"), k=k, n_questions=len(entries),
                        n_answerable=sum(e.get("answerable", True) for e in entries),
                        excluded_invalid_entries=bad, only_verified=only_verified,
                        provider=ctx.generator.active, embedding=ctx.retriever.embedder.status(),
                        reranker=ctx.retriever.reranker.status(), verifier=ctx.verifier.status(),
                        python=sys.version.split()[0], platform=platform.platform(), indexing=indexing,
                        thresholds=dict(support=ctx.settings.support_threshold, partial=ctx.settings.partial_threshold,
                                        max_retries=ctx.settings.max_retries, min_query_coverage=ctx.settings.min_query_coverage)),
           "experiments": {}, "per_question": []}
    total_steps, step = len(exps) * len(entries), 0
    for eid, cfg in exps.items():
        agg = {m: [] for m in ["precision", "recall", "mrr", "ndcg", "hit", "kw_recall", "kw_full", "faith", "ctx_rel",
                               "cite_ok", "cite_n", "claims", "unsup_claims", "strict_ungrounded", "ans_with_unsup",
                               "abstained", "retr_ms", "total_ms", "draft_faith"]}
        unans_abstain, unans_n, ans_abstain, ans_n = 0, 0, 0, 0
        for e in entries:
            step += 1
            if progress:
                progress(step / total_steps, f"{eid}: {e['id']}")
            ans = ctx.qa.ask(sid, e["question"], mode=cfg["mode"], rerank=cfg["rerank"], verify=cfg["verify"], gate=cfg["verify"],
                             final_k=k, log_to_db=False)
            answerable = e.get("answerable", True)
            hits = ans.retrieval.hits if ans.retrieval else []
            agg["retr_ms"].append(ans.timings.get("retrieval_ms", 0.0)); agg["total_ms"].append(ans.timings.get("total_ms", 0.0))
            row = dict(exp=eid, id=e["id"], answerable=answerable, abstained=ans.abstained, answer=ans.text)
            if answerable:
                gold = gold_chunks[e["id"]]
                # one relevance list over ALL retrieved passages (rank order), total relevant = gold chunks in corpus
                stage_hits = (ans.retrieval.stages.get("rerank") or ans.retrieval.stages.get("rrf")
                              or ans.retrieval.stages.get("bm25") or ans.retrieval.stages.get("dense") or hits) if ans.retrieval else []
                ranked = hits if hits else stage_hits
                rels = [int(any(h.chunk.id == g.id for g in gold)) for h in ranked]
                for m, v in rm.all_metrics(rels, k, len(gold)).items():
                    agg[m].append(v)
                agg["ctx_rel"].append(am.context_relevance([h.chunk.text for h in ranked], e["evidence_phrases"], e["answer_keywords"]))
                ans_n += 1; ans_abstain += ans.abstained
                kr = am.keyword_recall(ans.text if not ans.abstained else "", e["answer_keywords"])
                agg["kw_recall"].append(kr); agg["kw_full"].append(float(kr == 1.0))
                row.update(rels=rels, kw_recall=kr)
            else:
                unans_n += 1; unans_abstain += ans.abstained

            # claim-level judging (same judge for every experiment)
            claims = [r.claim for r in (ans.results + ans.removed)] if ans.verified else [r.claim for r in ans.results]
            judged_final = []
            if not ans.abstained and ans.results:
                ctx_hits = [Hit(c) for c in (gold_chunks.get(e["id"]) or [])] + list(hits)
                final_claims = [r.claim for r in ans.results]
                judged_final = ctx.verifier.verify_all(sid, final_claims, ctx_hits)
                n_un = sum(r.label == UNSUPPORTED for r in judged_final)
                agg["claims"].append(len(judged_final)); agg["unsup_claims"].append(n_un)
                agg["faith"].append(ctx.verifier.faithfulness(judged_final))
                agg["ans_with_unsup"].append(float(n_un > 0))
                agg["strict_ungrounded"].append(sum(am.ungrounded_claim(c.text, corpus_text) for c in final_claims) / len(final_claims))
                row.update(faith=agg["faith"][-1], n_claims=len(judged_final), n_unsupported=n_un)
                if ans.verified:
                    agg["draft_faith"].append(ans.draft_faithfulness)
                if answerable:
                    cited = [(c.passage, keys[c.paper_id], c.page) for c in ans.citations]
                    ok, n = cm.citation_accuracy(cited, e)
                    agg["cite_ok"].append(ok); agg["cite_n"].append(n)
            out["per_question"].append(row)
        mean = lambda xs: round(float(np.mean(xs)), 4) if xs else None
        p95 = lambda xs: round(float(np.percentile(xs, 95)), 1) if xs else None
        total_claims = sum(agg["claims"])
        out["experiments"][eid] = dict(
            name=cfg["name"], config={k_: v for k_, v in cfg.items() if k_ != "name"},
            retrieval={"precision@k": mean(agg["precision"]), "recall@k": mean(agg["recall"]), "mrr": mean(agg["mrr"]),
                       "ndcg@k": mean(agg["ndcg"]), "hit@k": mean(agg["hit"])},
            answer={"correctness_keyword_recall": mean(agg["kw_recall"]), "correct_full_match": mean(agg["kw_full"]),
                    "faithfulness": mean(agg["faith"]), "context_relevance": mean(agg["ctx_rel"]),
                    "citation_accuracy": round(sum(agg["cite_ok"]) / sum(agg["cite_n"]), 4) if sum(agg["cite_n"]) else None,
                    "unsupported_claim_rate": round(sum(agg["unsup_claims"]) / total_claims, 4) if total_claims else None,
                    "hallucination_rate_answers": mean(agg["ans_with_unsup"]),
                    "strict_ungrounded_claim_rate": mean(agg["strict_ungrounded"]),
                    "draft_faithfulness_before_correction": mean(agg["draft_faith"]),
                    "abstain_rate_on_answerable": round(ans_abstain / ans_n, 4) if ans_n else None,
                    "abstain_rate_on_unanswerable": round(unans_abstain / unans_n, 4) if unans_n else None},
            performance={"retrieval_ms_mean": mean(agg["retr_ms"]), "total_ms_mean": mean(agg["total_ms"]),
                         "total_ms_p95": p95(agg["total_ms"]), "peak_rss_mb": round(_rss_mb(), 1)},
            n_claims=total_claims)
    return out


def save_results(res: dict, name: str | None = None, update_latest: bool = True) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / (name or f"run_{stamp}.json")
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    if update_latest:
        (RESULTS_DIR / "latest.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return path


def results_markdown(res: dict) -> str:
    m = res["meta"]
    lines = [f"# Experiment results ({m['created']})", "",
             f"{m['n_questions']} questions ({m['n_answerable']} answerable), k={m['k']}, generator=`{m['provider']}`, "
             f"embeddings=`{m['embedding']['backend']}`, reranker=`{m['reranker']['backend']}`, verifier=`{m['verifier']['method']}`.", ""]
    def table(title, section, keys):
        lines.extend([f"## {title}", "", "| Exp | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)])
        for eid, e in res["experiments"].items():
            lines.append(f"| {eid} | " + " | ".join("–" if e[section].get(k) is None else str(e[section][k]) for k in keys) + " |")
        lines.append("")
    table("Retrieval", "retrieval", ["precision@k", "recall@k", "mrr", "ndcg@k", "hit@k"])
    table("Answer quality", "answer", ["correctness_keyword_recall", "correct_full_match", "faithfulness", "context_relevance",
                                      "citation_accuracy", "unsupported_claim_rate", "hallucination_rate_answers",
                                      "strict_ungrounded_claim_rate", "abstain_rate_on_answerable", "abstain_rate_on_unanswerable"])
    table("Performance", "performance", ["retrieval_ms_mean", "total_ms_mean", "total_ms_p95", "peak_rss_mb"])
    return "\n".join(lines)
