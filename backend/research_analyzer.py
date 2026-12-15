"""Evidence-linked extraction of research aspects (objective, method, datasets, limitations, ...) from one paper.

With a capable LLM the statements are generated *from the retrieved passages only* and then claim-verified.
Without one, verbatim sentences are selected with cue patterns. Either way every item carries its page + passage,
and when nothing qualifies the aspect is reported as "Not reported" (never guessed).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from database.models import Paper
from .evidence_verifier import SUPPORTED, PARTIAL
from .claim_extractor import Claim
from .llm_generator import GenerationError, format_passages, parse_cites, strip_cites
from .textutils import split_sentences, tokenize

log = logging.getLogger(__name__)
NOT_REPORTED = "Not reported"

# (regex, weight). An item needs total cue weight >= min_score to be reported.
ASPECTS: dict[str, dict] = {
    "objective": dict(
        label="Research objective", min_score=1.5, sections=("abstract", "introduction", "front matter"),
        queries=["main objective and research goal of the paper", "problem addressed by this work", "we propose we introduce we present"],
        cues=[(r"\bwe (propose|introduce|present|study|investigate|address|develop|explore|aim|focus)\b", 2),
              (r"\b(this|our) (paper|work|study|approach)\b", 1), (r"\b(objective|goal|aim)s?\b", 1.5), (r"\bproblem of\b", 1)]),
    "methodology": dict(
        label="Methodology", min_score=1.5, sections=("method", "model", "approach", "architecture", "abstract", "introduction"),
        queries=["proposed methodology and approach", "model architecture and how it works", "training procedure and implementation"],
        cues=[(r"\bwe (use|employ|train|adopt|apply|design|build|implement|fine-?tune|combine|learn)\w*", 1.5),
              (r"\b(architecture|framework|pipeline|procedure|consists of|composed of|encoder|decoder|retriever|generator)\b", 1.2),
              (r"\b(our|the proposed) (model|method|approach|system)\b", 1)]),
    "algorithms": dict(
        label="Algorithms / models", min_score=1.2, sections=("method", "model", "approach", "architecture", "training"),
        queries=["algorithm and model components used", "optimizer, attention mechanism, encoder, decoder, loss function"],
        cues=[(r"\b(algorithm|attention|transformer|encoder|decoder|network|bm25|lstm|cnn|rnn|bert|bart|gpt|optimi[sz]er|adam|beam search|softmax|dropout|embedding|retriev\w+|loss)\b", 1.2),
              (r"\b(uses?|based on|employs?|adopts?|built on|implemented)\b", 0.8)]),
    "datasets": dict(
        label="Datasets", min_score=1.5, sections=("experiment", "setup", "data", "evaluation", "training", "result"),
        queries=["datasets used for training and evaluation", "benchmark corpus test set", "evaluated on"],
        cues=[(r"\b(datasets?|corpus|corpora|benchmarks?|treebank|test set|dev set|training data|training set)\b", 1.5),
              (r"\b(trained|evaluated|tested|fine-?tuned|pre-?trained) on\b", 1.5), (r"\b(wmt|squad|glue|mnli|wikipedia|triviaqa|natural questions|conll|swag)\b", 1)]),
    "metrics": dict(
        label="Evaluation metrics", min_score=1.2, sections=("experiment", "result", "evaluation", "setup"),
        queries=["evaluation metrics used", "accuracy F1 BLEU exact match top-k recall", "performance measure"],
        cues=[(r"\b(accuracy|f1|bleu|rouge|exact match|em|precision|recall|perplexity|mrr|ndcg|auc|top-?\d+|error rate|metric|score)\b", 1.2),
              (r"\b(evaluat\w+|measure\w*|report\w*)\b", 0.6)]),
    "results": dict(
        label="Key results", min_score=2.0, sections=("result", "experiment", "abstract", "evaluation", "conclusion"),
        queries=["main experimental results and performance", "outperforms state-of-the-art improvement over baseline", "achieves score"],
        cues=[(r"\b(achiev\w+|outperform\w*|state[- ]of[- ]the[- ]art|improv\w+|obtain\w*|reach\w*|surpass\w*|establish\w*)\b", 1.5),
              (r"\d+(\.\d+)?\s?(%|bleu|f1|points?)?", 0.8), (r"\b(results?|performance)\b", 0.6)]),
    "limitations": dict(
        label="Limitations", min_score=2.0, sections=("limitation", "discussion", "conclusion", "analysis", "result", "ablation"),
        queries=["limitations and weaknesses of the approach", "does not work fails cannot challenges drawbacks", "not explored left for future investigation"],
        cues=[(r"\blimitations?\b", 3), (r"\b(limited to|limited by|is limited|are limited)\b", 2.5),
              (r"\b(fail\w*|unable to|cannot|can not|struggle\w*|drawbacks?|weakness\w*|shortcomings?)\b", 2),
              (r"\b(does not|do not|did not|not (yet )?(explored|investigated|evaluated|addressed|considered))\b", 1.5),
              (r"\b(expensive|costly|computationally|requires? (a )?large|bias\w*|difficult\w*|challeng\w+|restrict\w+|sensitive to)\b", 1.2),
              (r"\bhowever\b", 0.5)]),
    "future_work": dict(
        label="Future work", min_score=2.0, sections=("conclusion", "discussion", "future", "limitation"),
        queries=["future work and research directions", "we plan to explore in future", "left for future work"],
        cues=[(r"\bfuture (work|research|directions?|studies|extensions?)\b", 3), (r"\bin (the )?future\b", 2.5),
              (r"\b(we (plan|intend|hope|leave|will|would like)|left (for|to)|remains? (an )?open|next steps?)\b", 2),
              (r"\b(further|more) (investigat|explor|stud|research|work)\w*", 1.5), (r"\b(will|could) (be )?(explor|investigat|extend)\w*", 1.2)]),
    "contributions": dict(
        label="Contributions", min_score=2.0, sections=("abstract", "introduction", "conclusion", "front matter"),
        queries=["main contributions of this paper", "we make the following contributions novel first to"],
        cues=[(r"\bcontributions?\b", 3), (r"\b(novel|first to|new (model|method|approach|architecture))\b", 1.5),
              (r"\bwe (make|provide|propose|introduce|present|release|show|demonstrate)\b", 1.5)]),
}


@dataclass
class Finding:
    text: str
    page: int
    page_label: str
    section: str
    chunk_id: int
    paper_id: int
    title: str
    confidence: float
    method: str = "verbatim"                 # verbatim | llm-verified
    passage: str = ""
    verification: str = ""


@dataclass
class AspectResult:
    aspect: str
    paper_id: int
    findings: list[Finding] = field(default_factory=list)
    method: str = ""

    @property
    def found(self) -> bool:
        return bool(self.findings)


def _jaccard(a: str, b: str) -> float:
    x, y = set(tokenize(a)), set(tokenize(b))
    return len(x & y) / max(len(x | y), 1)


class ResearchAnalyzer:
    def __init__(self, retriever, generator, verifier, settings):
        self.retriever, self.generator, self.verifier, self.s = retriever, generator, verifier, settings

    # ---------------------------------------------------------------- candidate passages
    def _candidates(self, sid: str, paper_id: int, queries: list[str], k: int = 8):
        best: dict[int, tuple] = {}
        for q in queries:
            res = self.retriever.retrieve(sid, q, [paper_id], mode="hybrid", rerank=True, final_k=k)
            for h in res.hits:
                if h.chunk.id not in best or h.score > best[h.chunk.id][0]:
                    best[h.chunk.id] = (h.score, h)
        return [h for _, h in sorted(best.values(), key=lambda x: -x[0])]

    def extract(self, sid: str, paper: Paper, aspect: str, max_items: int = 4, use_llm: bool = True) -> AspectResult:
        spec = ASPECTS[aspect]
        hits = self._candidates(sid, paper.id, spec["queries"])
        if use_llm and self.generator.has_strong and hits:
            try:
                r = self._llm_extract(sid, paper, aspect, spec, hits, max_items)
                if r is not None:
                    return r
            except GenerationError as e:
                log.warning("LLM extraction failed (%s); using cue-based extraction", e)
        return self._cue_extract(paper, aspect, spec, hits, max_items)

    # ---------------------------------------------------------------- cue-based (no LLM needed)
    def _cue_extract(self, paper, aspect, spec, hits, max_items) -> AspectResult:
        cues = [(re.compile(p, re.I), w) for p, w in spec["cues"]]
        scored = []
        for rank, h in enumerate(hits):
            c = h.chunk
            sec_bonus = 1.0 if any(k in c.section.lower() for k in spec["sections"]) else 0.0
            if aspect in ("limitations", "future_work") and "limitation" in c.section.lower():
                sec_bonus += 1.5
            if c.kind != "text" and aspect not in ("datasets", "metrics", "results"):
                continue
            for sent in split_sentences(c.text):
                if len(sent.split()) < 6 or len(sent.split()) > 80 or sent.endswith("?"):
                    continue
                cue = sum(w for rx, w in cues if rx.search(sent))
                if cue <= 0:
                    continue
                score = cue + sec_bonus + 1.0 / (1 + rank)
                if cue + sec_bonus >= spec["min_score"]:
                    scored.append((score, sent, c))
        scored.sort(key=lambda x: -x[0])
        picked: list[tuple] = []
        for sc, sent, c in scored:
            if all(_jaccard(sent, p[1]) < 0.55 for p in picked):
                picked.append((sc, sent, c))
            if len(picked) >= max_items:
                break
        picked.sort(key=lambda x: (x[2].page, x[2].idx))
        fs = [Finding(sent, c.page, c.page_label, c.section, c.id, c.paper_id, c.title, round(min(sc / 6, 1), 2),
                      "verbatim", c.text) for sc, sent, c in picked]
        return AspectResult(aspect, paper.id, fs, "cue-based sentence selection")

    # ---------------------------------------------------------------- LLM-based, evidence-bound & verified
    def _llm_extract(self, sid, paper, aspect, spec, hits, max_items) -> AspectResult | None:
        hits = hits[:8]
        system = ("You extract facts from research-paper passages. Use ONLY the passages. Never use outside knowledge. "
                  "Output up to %d short bullet points, each ending with the supporting passage number like [2]. "
                  "If the passages do not explicitly state it, output exactly: NOT REPORTED" % max_items)
        user = (f"Paper: {paper.title}\nExtract: {spec['label']}\n\nPassages:\n{format_passages(hits)}")
        raw = self.generator.complete(system, user, 600)
        if "NOT REPORTED" in raw.upper() and "[" not in raw:
            return AspectResult(aspect, paper.id, [], "llm: not reported")
        findings = []
        for line in raw.splitlines():
            t = re.sub(r"^([-*•]|\d+[.)])\s*", "", line.strip())
            if len(t.split()) < 3:
                continue
            claim = Claim(strip_cites(t), "stated", parse_cites(t))
            r = self.verifier.verify_claim(sid, claim, hits, [paper.id])
            if r.label in (SUPPORTED, PARTIAL) and r.best:
                c = r.best.chunk
                findings.append(Finding(claim.text, c.page, c.page_label, c.section, c.id, c.paper_id, c.title,
                                        round(r.score, 2), "llm-verified", c.text, r.label))
        return AspectResult(aspect, paper.id, findings[:max_items], "LLM extraction + claim verification")

    def analyze_paper(self, sid: str, paper: Paper, aspects: list[str] | None = None, **kw) -> dict[str, AspectResult]:
        return {a: self.extract(sid, paper, a, **kw) for a in (aspects or list(ASPECTS))}
