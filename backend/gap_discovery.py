"""Research-gap assistance. Everything is derived from, and linked to, evidence in the uploaded papers.

Outputs are *potential* gaps relative to the uploaded collection only; they are NOT claims of global novelty.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from database.models import Paper
from .llm_generator import GenerationError
from .paper_comparator import PaperComparator, condense
from .research_analyzer import ResearchAnalyzer, Finding
from .textutils import tokenize

log = logging.getLogger(__name__)
DISCLAIMER = ("These are *potential* research gaps inferred only from the papers you uploaded. They are not proof of novelty — "
              "check the wider literature before treating any of them as an open problem.")


@dataclass
class Theme:
    label: str
    findings: list[Finding]
    kind: str                     # limitation | future_work

    @property
    def papers(self) -> list[str]:
        return sorted({f.title for f in self.findings})

    @property
    def recurring(self) -> bool:
        return len({f.paper_id for f in self.findings}) >= 2


@dataclass
class Opportunity:
    text: str
    basis: list[Finding]
    kind: str                     # recurring-limitation | stated-future-work | dataset-divergence | metric-divergence | method-divergence | llm
    label: str = "Potential research gap"


@dataclass
class GapReport:
    limitations: dict[int, list[Finding]]
    future_work: dict[int, list[Finding]]
    themes: list[Theme]
    differences: list[Opportunity]
    opportunities: list[Opportunity]
    disclaimer: str = DISCLAIMER


class GapDiscovery:
    def __init__(self, analyzer: ResearchAnalyzer, comparator: PaperComparator, embedder, generator):
        self.an, self.cmp, self.embedder, self.generator = analyzer, comparator, embedder, generator

    # ------------------------------------------------------------ clustering recurring statements
    def _cluster(self, findings: list[Finding], kind: str, thr: float = 0.5) -> list[Theme]:
        if not findings:
            return []
        v = self.embedder.encode([f.text for f in findings])
        groups: list[list[int]] = []
        cents: list[np.ndarray] = []
        for i in range(len(findings)):
            sims = [float(v[i] @ c) for c in cents]
            if sims and max(sims) >= thr:
                g = int(np.argmax(sims)); groups[g].append(i)
                c = v[groups[g]].mean(0); cents[g] = c / (np.linalg.norm(c) or 1)
            else:
                groups.append([i]); cents.append(v[i])
        themes = []
        for g in groups:
            fs = [findings[i] for i in g]
            words = Counter(w for f in fs for w in set(tokenize(f.text)) if len(w) > 3)
            label = " / ".join(w for w, _ in words.most_common(3)) or "misc"
            themes.append(Theme(label, fs, kind))
        return sorted(themes, key=lambda t: (-len({f.paper_id for f in t.findings}), -len(t.findings)))

    def analyze(self, sid: str, papers: list[Paper], use_llm: bool = True) -> GapReport:
        lims = {p.id: self.an.extract(sid, p, "limitations", max_items=5).findings for p in papers}
        futs = {p.id: self.an.extract(sid, p, "future_work", max_items=4).findings for p in papers}
        themes = self._cluster([f for fs in lims.values() for f in fs], "limitation") + \
                 self._cluster([f for fs in futs.values() for f in fs], "future_work")
        table = self.cmp.compare(sid, papers, ["methodology", "algorithms", "datasets", "metrics"])
        diffs = self._differences(papers, table)
        opps = self._opportunities(papers, themes, futs, diffs)
        if use_llm and self.generator.has_strong and (themes or diffs):
            try:
                opps += self._llm_synthesis(papers, themes, diffs)
            except GenerationError as e:
                log.warning("LLM gap synthesis skipped: %s", e)
        return GapReport(lims, futs, themes, diffs, opps)

    # ------------------------------------------------------------ cross-paper differences
    def _differences(self, papers, table) -> list[Opportunity]:
        out = []
        for field_, kind, noun in (("datasets", "dataset-divergence", "datasets"), ("metrics", "metric-divergence", "evaluation metrics"),
                                   ("algorithms", "method-divergence", "algorithms/components")):
            per = {}
            for p in papers:
                c = table[field_][p.id]
                if c.findings:
                    per[p.id] = (p, {x.strip().lower(): x.strip() for x in re.split(r",\s*", c.value) if x.strip()}, c)
            if len(per) < 2:
                continue
            sets = [set(v[1]) for v in per.values()]
            common = set.intersection(*sets)
            if len(common) == 0 or any(s - common for s in sets):
                desc = "; ".join(f"{p.title[:40]}: {', '.join(list(d.values())[:4]) or '—'}" for p, d, _ in per.values())
                basis = [f for _, _, c in per.values() for f in c.findings[:1]]
                shared = f" Shared across all: {', '.join(sorted(common))}." if common else " Nothing is shared across all compared papers."
                out.append(Opportunity(f"The papers differ in {noun} — {desc}.{shared}", basis, kind, "Observed difference"))
        return out

    # ------------------------------------------------------------ templated, evidence-linked opportunities
    def _opportunities(self, papers, themes, futs, diffs) -> list[Opportunity]:
        opps = []
        for t in themes:
            if t.kind == "limitation" and t.recurring:
                opps.append(Opportunity(
                    f"A limitation recurs in {len({f.paper_id for f in t.findings})} papers ({'; '.join(t.papers)}): "
                    f"“{t.findings[0].text}” Within this collection no paper reports resolving it, so it may be worth investigating.",
                    t.findings, "recurring-limitation"))
        for p in papers:
            for f in futs.get(p.id, [])[:2]:
                opps.append(Opportunity(f"The authors of “{p.title}” themselves name this as future work: “{f.text}”", [f], "stated-future-work"))
        for d in diffs:
            if d.kind == "dataset-divergence":
                opps.append(Opportunity("Because the papers are evaluated on different datasets, a head-to-head comparison on a common "
                                        "benchmark is not available in this collection — a potential evaluation gap. " + d.text, d.basis, d.kind))
            elif d.kind == "metric-divergence":
                opps.append(Opportunity("Because the papers report different metrics, results are not directly comparable — "
                                        "a unified evaluation protocol could be a potential contribution. " + d.text, d.basis, d.kind))
        return opps

    # ------------------------------------------------------------ optional LLM synthesis (evidence numbered, validated)
    def _llm_synthesis(self, papers, themes, diffs) -> list[Opportunity]:
        ev: list[Finding] = []
        lines = []
        for t in themes[:8]:
            for f in t.findings[:2]:
                ev.append(f); lines.append(f"[{len(ev)}] ({f.title[:40]}, p.{f.page}, {t.kind}) {f.text}")
        for d in diffs:
            for f in d.basis[:2]:
                ev.append(f); lines.append(f"[{len(ev)}] ({f.title[:40]}, p.{f.page}, {d.kind}) {f.text}")
        system = ("You help identify POTENTIAL research gaps. Use ONLY the numbered evidence. Write up to 4 bullet points, each a concrete "
                  "research opportunity ending with the evidence numbers it rests on like [2][5]. Start each with 'Potential gap:'. "
                  "Do not claim anything is unexplored in the wider literature.")
        raw = self.generator.complete(system, "Evidence:\n" + "\n".join(lines), 700)
        out = []
        for line in raw.splitlines():
            nums = [int(n) for n in re.findall(r"\[(\d+)\]", line) if 1 <= int(n) <= len(ev)]
            text = re.sub(r"\s*\[\d+\]", "", re.sub(r"^([-*•]|\d+[.)])\s*", "", line.strip()))
            if nums and len(text.split()) > 5:
                out.append(Opportunity(text, [ev[n - 1] for n in nums], "llm", "Potential research gap (LLM-suggested)"))
        return out
