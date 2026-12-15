"""Claim-level verification: is each claim entailed by evidence in the uploaded papers?

For every claim we (1) collect candidate passages (those the generator cited, the passages it was shown, and fresh
hybrid retrieval *for the claim itself*), (2) score each with an NLI cross-encoder (entailment / contradiction) when
available, otherwise a lexical + dense heuristic, (3) penalise numbers / named entities absent from the passage,
(4) label Supported / Partially Supported / Unsupported by threshold.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import numpy as np

from config import Settings
from database.models import Chunk
from .claim_extractor import Claim
from .embeddings import EmbeddingModel
from .textutils import entities, numbers, split_sentences, tokenize

log = logging.getLogger(__name__)
import re

_VERB = re.compile(r"\b(is|are|was|were|be|has|have|had|can|will|does|do|did|uses?|used|achiev\w+|reach\w*|obtain\w*|train\w*|"
                   r"employ\w*|appl\w+|consist\w*|contain\w*|predict\w*|outperform\w*|learn\w*|requir\w*|show\w*|propos\w*|"
                   r"introduc\w*|report\w*|mask\w*|pre-?train\w*|evaluat\w*|improv\w*|compar\w*|combin\w*|generat\w*)\b", re.I)


def is_fragment(text: str) -> bool:
    """Short noun-phrase answers ("Adam optimizer") are not declarative sentences, so NLI cannot judge them."""
    return len(tokenize(text)) <= 8 and not _VERB.search(text)


SUPPORTED, PARTIAL, UNSUPPORTED, UNVERIFIED = "Supported", "Partially Supported", "Unsupported", "Not verified"
_NLI: dict[str, object] = {}
_NLI_LOCK = threading.Lock()


@dataclass
class EvidenceItem:
    chunk: Chunk
    score: float
    entailment: float | None
    contradiction: float | None
    snippet: str
    origin: str                      # cited | context | claim-retrieval


@dataclass
class ClaimResult:
    claim: Claim
    label: str
    score: float
    evidence: list[EvidenceItem] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def best(self) -> EvidenceItem | None:
        return self.evidence[0] if self.evidence else None


class EvidenceVerifier:
    def __init__(self, retriever, settings: Settings, embedder: EmbeddingModel, use_nli: bool = True):
        self.retriever, self.s, self.embedder = retriever, settings, embedder
        self.use_nli = use_nli
        self.nli_error = ""
        self._nli = None
        self._ent = self._con = 0

    # ---------------- NLI
    @property
    def nli(self):
        if self._nli is None and self.use_nli:
            with _NLI_LOCK:
                try:
                    if self.s.nli_model not in _NLI:
                        from sentence_transformers import CrossEncoder
                        _NLI[self.s.nli_model] = CrossEncoder(self.s.nli_model)
                    self._nli = _NLI[self.s.nli_model]
                    labels = [l.lower() for l in self._nli.model.config.id2label.values()]
                    self._ent, self._con = labels.index("entailment"), labels.index("contradiction")
                except Exception as e:
                    self.use_nli, self.nli_error = False, str(e)[:200]
                    log.warning("NLI model unavailable (%s); heuristic verification only", e)
        return self._nli

    def status(self) -> dict:
        _ = self.nli
        return {"method": "NLI cross-encoder + number/entity checks" if self._nli is not None else "lexical/dense heuristic + number/entity checks",
                "model": self.s.nli_model if self._nli is not None else "-", "error": self.nli_error}

    def _nli_probs(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        logits = np.asarray(self.nli.predict(pairs, show_progress_bar=False), dtype=float)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return [(float(r[self._ent]), float(r[self._con])) for r in p]

    # ---------------- scoring
    @staticmethod
    def best_sentence(claim: str, passage: str) -> str:
        sents = split_sentences(passage) or [passage]
        ct = set(tokenize(claim))
        return max(sents, key=lambda s: (len(ct & set(tokenize(s))) / max(len(ct), 1), len(s)))

    def _heuristic(self, claim: str, passage: str, sim: float) -> float:
        ct = set(tokenize(claim))
        if not ct:
            return 0.0
        lex = len(ct & set(tokenize(passage))) / len(ct)
        return 0.65 * lex + 0.35 * max(sim, 0.0)

    @staticmethod
    def _missing(claim: str, passage: str):
        pt = set(tokenize(passage))
        mn = sorted(numbers(claim) - numbers(passage))
        me = sorted(e for e in entities(claim) if not (set(tokenize(e)) <= pt))
        return mn, me

    def _score_candidates(self, claim: Claim, cands: list[tuple[Chunk, str]]) -> list[EvidenceItem]:
        texts = [c.text for c, _ in cands]
        sims = self.embedder.encode(texts) @ self.embedder.encode([claim.text])[0]
        heur = [self._heuristic(claim.text, t, float(s)) for t, s in zip(texts, sims)]
        frag = is_fragment(claim.text)
        use_nli = self.nli is not None and not frag
        if frag:       # span check: how much of the short answer literally occurs in the passage
            ct = set(tokenize(claim.text))
            heur = [0.75 * len(ct & set(tokenize(t))) / max(len(ct), 1) + 0.25 * max(float(sm), 0.0) for t, sm in zip(texts, sims)]
        order = np.argsort(heur)[::-1][:4] if use_nli else range(len(cands))
        out: list[EvidenceItem] = []
        if use_nli:
            pairs, owners = [], []
            for i in order:
                sent = self.best_sentence(claim.text, texts[i])
                pairs += [(texts[i], claim.text), (sent, claim.text)]; owners += [i, i]
            probs = self._nli_probs(pairs)
            per: dict[int, tuple[float, float]] = {}
            for i, (e, c) in zip(owners, probs):
                if i not in per or e > per[i][0]:
                    per[i] = (e, c)
        for i in order:
            chunk, origin = cands[i]
            mn, me = self._missing(claim.text, chunk.text)
            n_tot, e_tot = len(numbers(claim.text)) or 1, len(entities(claim.text)) or 1
            pen = (1 - 0.6 * len(mn) / n_tot) * (1 - 0.5 * len(me) / e_tot)
            if use_nli:
                ent, con = per[i]
                base = 0.85 * ent + 0.15 * heur[i]
                if ent < 0.2:
                    base = min(base, 0.8 * ent + 0.1 * heur[i])
            else:
                ent = con = None
                base = heur[i]
            out.append(EvidenceItem(chunk, round(float(base * pen), 3), ent, con,
                                    self.best_sentence(claim.text, chunk.text), origin))
        return sorted(out, key=lambda e: -e.score)

    # ---------------- public API
    def verify_claim(self, sid: str, claim: Claim, context_hits: list, paper_ids: list[int] | None = None) -> ClaimResult:
        cands: dict[int, tuple[Chunk, str]] = {}
        for n in claim.cited:
            if 1 <= n <= len(context_hits):
                c = context_hits[n - 1].chunk; cands.setdefault(c.id, (c, "cited"))
        for h in context_hits:
            cands.setdefault(h.chunk.id, (h.chunk, "context"))
        try:
            res = self.retriever.retrieve(sid, claim.text, paper_ids=paper_ids, mode="hybrid", rerank=True, final_k=3)
            for h in res.hits:
                cands.setdefault(h.chunk.id, (h.chunk, "claim-retrieval"))
        except Exception as e:                                   # never let verification crash the answer
            log.warning("claim retrieval failed: %s", e)
        if not cands or len(tokenize(claim.text)) == 0:
            return ClaimResult(claim, UNSUPPORTED, 0.0, note="no evidence available")
        items = self._score_candidates(claim, list(cands.values()))
        if claim.kind == "inferred" and len(items) > 1:           # inference may combine two passages
            combo = Chunk(-1, items[0].chunk.paper_id, sid, items[0].chunk.page, items[0].chunk.page_label, "combined",
                          "text", items[0].chunk.text + " " + items[1].chunk.text, 0, {}, items[0].chunk.title)
            joint = self._score_candidates(claim, [(combo, "context")])[0]
            if joint.score > items[0].score:
                joint.chunk, joint.snippet = items[0].chunk, joint.snippet
                items[0] = EvidenceItem(items[0].chunk, joint.score, joint.entailment, joint.contradiction, joint.snippet, "context")
                items.sort(key=lambda e: -e.score)
        best = items[0]
        mn, me = self._missing(claim.text, best.chunk.text)
        frag_note = "short answer checked by span containment" if is_fragment(claim.text) else ""
        label = SUPPORTED if best.score >= self.s.support_threshold else PARTIAL if best.score >= self.s.partial_threshold else UNSUPPORTED
        note = frag_note
        if best.contradiction is not None and best.contradiction > 0.5 and (best.entailment or 0) < 0.3:
            label, note = UNSUPPORTED, "evidence appears to contradict this claim"
        elif label != SUPPORTED and (mn or me):
            note = "claim contains details not found in the evidence"
        return ClaimResult(claim, label, best.score, [i for i in items if i.score >= self.s.partial_threshold * 0.6][:3] or items[:1],
                           mn if label != SUPPORTED else [], me if label != SUPPORTED else [], note)

    def verify_all(self, sid: str, claims: list[Claim], context_hits: list, paper_ids=None) -> list[ClaimResult]:
        return [self.verify_claim(sid, c, context_hits, paper_ids) for c in claims]

    @staticmethod
    def faithfulness(results: list[ClaimResult]) -> float:
        """Supported = 1, Partially = 0.5, Unsupported = 0."""
        if not results:
            return 0.0
        return sum({SUPPORTED: 1.0, PARTIAL: 0.5}.get(r.label, 0.0) for r in results) / len(results)
