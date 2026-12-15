from backend.citation_manager import CitationManager
from backend.claim_extractor import Claim
from backend.evidence_verifier import SUPPORTED, PARTIAL, ClaimResult, EvidenceItem


def test_citation_has_exact_pdf_page_and_printed_label(ctx, papers):
    a = ctx.qa.ask("default", "Which optimizer is used to train the Graph Sorter?", [papers["paper_a"].id], log_to_db=False)
    assert not a.abstained
    cit = next(c for c in a.citations if "Adam optimizer" in c.passage)
    assert cit.page == 3 and cit.page_label == "1"            # physical page 3, printed page "1" (front matter offset)
    assert "PDF p.3" in cit.reference() and "printed page 1" in cit.reference()
    assert ctx.citations.check(cit)


def test_citation_check_detects_tampering(ctx, papers):
    a = ctx.qa.ask("default", "Which optimizer is used to train the Graph Sorter?", [papers["paper_a"].id], log_to_db=False)
    c = a.citations[0]
    c.snippet = "this text is not in the passage"
    assert not ctx.citations.check(c)
    c.page += 1
    assert not ctx.citations.check(c)


def test_only_supporting_evidence_is_cited_and_deduped(ctx):
    chunks = ctx.db.get_chunks("default")
    ch = chunks[0]
    ev = lambda s: EvidenceItem(ch, s, 0.9, 0.0, "Same snippet.", "cited")
    results = [ClaimResult(Claim("claim one"), SUPPORTED, 0.9, [ev(0.9)]),
               ClaimResult(Claim("claim two"), PARTIAL, 0.5, [ev(0.5)]),
               ClaimResult(Claim("claim three"), "Unsupported", 0.1, [ev(0.1)])]
    cites, mapping = ctx.citations.build(results)
    assert len(cites) == 1 and mapping[0] == mapping[1] == [1] and 2 not in mapping     # unsupported claim gets no citation
    text = CitationManager.render(results[:2], mapping)
    assert "[1]" in text and "partially supported" in text
