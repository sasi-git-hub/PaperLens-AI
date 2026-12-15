"""End-to-end hallucination-aware QA: retrieve -> evidence gate -> generate -> verify claims -> correct (bounded) -> cite."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from config import Settings
from .citation_manager import Citation, CitationManager
from .claim_extractor import extract_claims
from .evidence_verifier import PARTIAL, SUPPORTED, UNSUPPORTED, UNVERIFIED, ClaimResult, EvidenceItem, EvidenceVerifier
from .hybrid_retriever import HybridRetriever, RetrievalResult
from .llm_generator import LLMGenerator
from .textutils import tokenize

log = logging.getLogger(__name__)
import re

_SUBJECT = re.compile(r"\b(paper|papers|article|articles|study|work|document|research)\b", re.I)
_OVERVIEW = re.compile(r"\b(about|summar\w+|overview|gist|main idea|tl;?dr|abstract|discuss\w*|talks?|focus\w*|deals? with|"
                       r"purpose|objective|goal|contribution\w*|propos\w+|problem|novel\w*)\b", re.I)
OVERVIEW_SECTIONS = ("abstract", "introduction", "front matter", "conclusion", "overview")
OVERVIEW_QUESTION = "What is this paper about? Summarize its main objective, approach and contributions."
OVERVIEW_QUERY = "main objective, problem addressed, proposed approach and key contributions of the paper"


def is_overview_question(q: str) -> bool:
    """'What is this paper about?', 'Summarize the paper' ... have no content words to match on."""
    return bool(_SUBJECT.search(q) and _OVERVIEW.search(q)) or bool(re.match(r"\s*(summari[sz]e|give (me )?an overview)", q, re.I))


ABSTAIN_TEXT = ("The uploaded papers do not contain enough evidence to answer this question reliably, "
                "so I will not guess.")


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    reason: str
    results: list[ClaimResult]                 # final, kept claims
    removed: list[ClaimResult]                 # unsupported claims dropped from the final answer
    citations: list[Citation]
    retrieval: RetrievalResult | None
    provider: str
    note: str = ""
    verified: bool = True
    draft_faithfulness: float = 0.0
    faithfulness: float = 0.0
    revisions: int = 0
    attempts: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def n_claims(self) -> int:
        return len(self.results) + len(self.removed)


class QAPipeline:
    def __init__(self, db, settings: Settings, retriever: HybridRetriever, generator: LLMGenerator,
                 verifier: EvidenceVerifier, citations: CitationManager):
        self.db, self.s, self.retriever, self.generator = db, settings, retriever, generator
        self.verifier, self.citations = verifier, citations

    def ask(self, sid: str, question: str, paper_ids: list[int] | None = None, *, mode: str = "hybrid",
            rerank: bool | None = None, verify: bool = True, gate: bool | None = None, final_k: int | None = None,
            max_retries: int | None = None, log_to_db: bool = True) -> Answer:
        t0 = time.perf_counter()
        gate = verify if gate is None else gate
        retries = self.s.max_retries if max_retries is None else max_retries
        overview = is_overview_question(question)
        if overview:
            rr = self._retrieve_overview(sid, question, paper_ids, mode, rerank, final_k)
        else:
            rr = self.retriever.retrieve(sid, question, paper_ids, mode=mode, rerank=rerank, final_k=final_k)
        # Overview questions are answered/verified against the overview query so claims are judged on topical relevance.
        ans = self._answer(sid, OVERVIEW_QUESTION if overview else question, paper_ids, rr, verify, gate and not overview, retries, overview)
        ans.question = question
        ans.retrieval = rr
        ans.timings["retrieval_ms"] = rr.timings["total_ms"]
        ans.timings["total_ms"] = (time.perf_counter() - t0) * 1000
        if log_to_db:
            self.db.log_qa(sid, dict(question=question, answer=ans.text, abstained=ans.abstained, faithfulness=ans.faithfulness,
                                     retrieval_ms=ans.timings["retrieval_ms"], total_ms=ans.timings["total_ms"],
                                     n_claims=ans.n_claims, n_unsupported=len(ans.removed), provider=ans.provider,
                                     payload={"citations": [c.__dict__ for c in ans.citations], "reason": ans.reason}))
            self.db.log_activity(sid, "question", question[:120])
        return ans

    def _retrieve_overview(self, sid, question, paper_ids, mode, rerank, final_k):
        """Evidence for 'what is this paper about': the passages that carry each paper's abstract (found by matching the
        stored abstract text, so page numbers stay exact) plus the best introduction/conclusion passage (max 3 papers)."""
        from .hybrid_retriever import Hit
        import time
        t0 = time.perf_counter()
        ids = paper_ids or [p.id for p in self.db.list_papers(sid)]
        hits: list[Hit] = []
        for pid in ids[:3]:
            paper = self.db.get_paper(pid)
            abs_tokens = set(tokenize(paper.abstract)) if paper and paper.abstract else set()
            chunks = [c for c in self.db.get_chunks(sid, [pid], ["text"]) if c.page <= 3]
            scored = []
            for c in chunks:
                toks = tokenize(c.text)
                if abs_tokens and toks:
                    scored.append((sum(t in abs_tokens for t in toks) / len(toks), c))
            picked = [c for sc, c in sorted(scored, key=lambda x: -x[0])[:2] if sc >= 0.6]
            for c in sorted(picked, key=lambda c: (c.page, c.idx)):
                hits.append(Hit(c, {"overview": 1.0}, {}, 1.0))
            extra = self.retriever.retrieve(sid, OVERVIEW_QUERY, [pid], mode=mode, rerank=rerank, final_k=2,
                                            sections=("introduction", "conclusion"), kinds=("text",)).hits
            for h in extra[:1]:
                if all(h.chunk.id != x.chunk.id for x in hits):
                    hits.append(h)
        if not hits:                         # no abstract/overview passages found: fall back to ordinary retrieval
            return self.retriever.retrieve(sid, OVERVIEW_QUERY, paper_ids, mode=mode, rerank=rerank, final_k=final_k)
        timings = {"bm25_ms": 0.0, "dense_ms": 0.0, "fusion_ms": 0.0, "rerank_ms": 0.0, "total_ms": (time.perf_counter() - t0) * 1000}
        return RetrievalResult(question, mode, hits, {}, timings, 1.0, False, dict(overview=True))

    # ------------------------------------------------------------------
    def _abstain(self, question, reason, provider="-", note="", verified=True, attempts=None) -> Answer:
        return Answer(question, ABSTAIN_TEXT, True, reason, [], [], [], None, provider, note, verified, attempts=attempts or [])

    def _answer(self, sid, question, paper_ids, rr: RetrievalResult, verify, gate, retries, overview=False) -> Answer:
        if not rr.hits:
            return self._abstain(question, "no passages retrieved (are any papers uploaded/selected?)")
        top = rr.hits[0]
        if gate:
            best = top.scores.get("rerank")
            if best is not None and best < self.s.min_evidence_score:
                return self._abstain(question, f"no retrieved passage is relevant to the question (best relevance {best:.4f} < {self.s.min_evidence_score})")
            if best is not None and best < self.s.weak_relevance and rr.coverage < self.s.min_query_coverage:
                return self._abstain(question, f"weak evidence: best relevance {best:.3f} and only {rr.coverage:.0%} of query terms appear in the papers")
            if best is None and rr.coverage < 0.34:
                return self._abstain(question, f"query terms are poorly covered by the papers (coverage {rr.coverage:.2f})")

        t = time.perf_counter()
        gen = self.generator.generate_answer(question, rr.hits, overview=overview)
        gen_ms = (time.perf_counter() - t) * 1000
        provider, note = gen.provider, gen.note
        if gen.insufficient or not gen.claims:
            return self._abstain(question, "the model found the evidence insufficient", provider, note, attempts=[{"draft": gen.raw}])

        claims = extract_claims(gen)
        if not verify:                       # baseline RAG: trust the generator, cite what it cited
            results = []
            for c in claims:
                ev = [EvidenceItem(rr.hits[n - 1].chunk, rr.hits[n - 1].score, None, None, rr.hits[n - 1].chunk.text[:200], "cited")
                      for n in c.cited if 1 <= n <= len(rr.hits)] or [EvidenceItem(top.chunk, top.score, None, None, top.chunk.text[:200], "context")]
                results.append(ClaimResult(c, UNVERIFIED, 0.0, ev))
            cites, mapping = self.citations.build(results)
            text = self.citations.render(results, mapping)
            a = Answer(question, text, False, "", results, [], cites, None, provider, note, verified=False)
            a.timings = {"generation_ms": gen_ms}
            return a

        attempts, first_faith, revisions, ver_ms = [], None, 0, 0.0
        while True:
            t = time.perf_counter()
            results = self.verifier.verify_all(sid, claims, rr.hits, paper_ids)
            ver_ms += (time.perf_counter() - t) * 1000
            faith = self.verifier.faithfulness(results)
            first_faith = faith if first_faith is None else first_faith
            bad = [r for r in results if r.label == UNSUPPORTED]
            attempts.append({"attempt": revisions, "claims": len(results), "unsupported": [r.claim.text for r in bad], "faithfulness": round(faith, 3)})
            if not bad or revisions >= retries:
                break
            revisions += 1                    # limited correction: regenerate with the failed claims as negative feedback
            t = time.perf_counter()
            gen2 = self.generator.generate_answer(question, rr.hits, feedback=[r.claim.text for r in bad], overview=overview)
            gen_ms += (time.perf_counter() - t) * 1000
            if gen2.insufficient or not gen2.claims:
                break
            new_claims = extract_claims(gen2)
            if [c.text for c in new_claims] == [c.text for c in claims]:
                break                         # generator repeated itself: stop early
            claims = new_claims

        kept = [r for r in results if r.label in (SUPPORTED, PARTIAL)]
        removed = [r for r in results if r.label == UNSUPPORTED]
        # supported != relevant: drop true statements that do not address the question
        if kept and not overview:
            rel = self.retriever.reranker.score(question, [r.claim.text for r in kept])
            off = [r for r, x in zip(kept, rel) if x < self.s.min_claim_relevance]
            for r in off:
                r.note = (r.note + " off-topic for the question").strip()
            kept = [r for r in kept if r not in off]
        if not kept:
            a = self._abstain(question, "every generated claim failed evidence verification", provider, note, attempts=attempts)
            a.removed, a.draft_faithfulness, a.revisions = removed, first_faith or 0.0, revisions
            a.timings = {"generation_ms": gen_ms, "verification_ms": ver_ms}
            return a
        cites, mapping = self.citations.build(kept, min_score=self.s.partial_threshold)
        text = self.citations.render(kept, mapping)
        a = Answer(question, text, False, "", kept, removed, cites, None, provider, note, True, first_faith or 0.0,
                   self.verifier.faithfulness(kept), revisions, attempts)
        a.timings = {"generation_ms": gen_ms, "verification_ms": ver_ms}
        return a
