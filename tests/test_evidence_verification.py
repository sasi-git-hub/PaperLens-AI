from backend.claim_extractor import Claim, extract_claims
from backend.evidence_verifier import PARTIAL, SUPPORTED, UNSUPPORTED
from backend.hybrid_retriever import Hit
from backend.llm_generator import DraftClaim, GeneratedAnswer, parse_structured


def verify(ctx, papers, text, kind="stated"):
    hits = ctx.retriever.retrieve("default", text, [papers["paper_a"].id], rerank=True, final_k=3).hits
    return ctx.verifier.verify_claim("default", Claim(text, kind), hits, [papers["paper_a"].id])


def test_supported_claim(ctx, papers):
    r = verify(ctx, papers, "The Graph Sorter is trained with the Adam optimizer using a learning rate of 0.003.")
    assert r.label == SUPPORTED and r.best.chunk.page == 3


def test_unsupported_claim_wrong_number_and_entity(ctx, papers):
    r = verify(ctx, papers, "The Graph Sorter is trained with the SGD optimizer at a learning rate of 0.5 on ImageNet.")
    assert r.label in (UNSUPPORTED, PARTIAL) and r.score < ctx.settings.support_threshold
    assert "0.5" in r.missing_numbers or "imagenet" in r.missing_entities


def test_fabricated_claim_is_unsupported(ctx, papers):
    r = verify(ctx, papers, "The model won the 2019 International Robotics Olympiad with a score of 97.3.")
    assert r.label == UNSUPPORTED


def test_contradiction_not_supported(ctx, papers):
    r = verify(ctx, papers, "The approach can handle widgets of any size without limitation.")
    assert r.label != SUPPORTED


def test_faithfulness_formula(ctx):
    from backend.evidence_verifier import ClaimResult
    mk = lambda l: ClaimResult(Claim("x"), l, 0.0)
    assert ctx.verifier.faithfulness([mk(SUPPORTED), mk(PARTIAL), mk(UNSUPPORTED), mk(UNSUPPORTED)]) == 0.375
    assert ctx.verifier.faithfulness([]) == 0.0


def test_claim_extraction_and_parse():
    claims, insuff = parse_structured("STATED:\n- A uses B [1]. C uses D; E uses F [2]\nINFERRED:\n- G likely implies H [1][2]")
    assert not insuff and [c.kind for c in claims].count("inferred") == 1
    ext = extract_claims(GeneratedAnswer(claims, False, "", "x"))
    assert any("E uses F" in c.text for c in ext) and all("[" not in c.text for c in ext)
    assert parse_structured("INSUFFICIENT EVIDENCE")[1] is True


class FakeGen:
    """First draft contains one supported and one fabricated claim; the corrected draft is clean."""
    name = "fake"
    def __init__(self, second_clean=True):
        self.calls, self.second_clean = [], second_clean
    def generate_answer(self, question, hits, feedback=None, overview=False):
        self.calls.append(feedback)
        good = DraftClaim("The Graph Sorter is trained with the Adam optimizer using a learning rate of 0.003.", "stated", [1])
        bad = DraftClaim("The Graph Sorter was trained on 4096 TPUs at the Moon Research Lab.", "stated", [1])
        return GeneratedAnswer([good] if feedback and self.second_clean else [good, bad], False, "", "fake")


def swap_generator(ctx, gen):
    old = ctx.qa.generator
    ctx.qa.generator = gen
    return old


def test_correction_loop_removes_hallucination(ctx, papers):
    gen = FakeGen(second_clean=True)
    old = swap_generator(ctx, gen)
    try:
        a = ctx.qa.ask("default", "How is the Graph Sorter trained?", [papers["paper_a"].id], log_to_db=False)
    finally:
        ctx.qa.generator = old
    assert a.revisions == 1 and gen.calls[1] and "Moon Research Lab" in gen.calls[1][0]    # feedback carried the bad claim
    assert a.draft_faithfulness == 0.5 and a.faithfulness == 1.0 and "Moon" not in a.text


def test_retry_limit_stops_and_filters(ctx, papers):
    gen = FakeGen(second_clean=False)                # generator never fixes itself
    old = swap_generator(ctx, gen)
    ctx.settings.max_retries = 2
    try:
        a = ctx.qa.ask("default", "How is the Graph Sorter trained?", [papers["paper_a"].id], log_to_db=False)
    finally:
        ctx.qa.generator = old
    assert len(gen.calls) <= 3 and a.revisions <= 2          # initial + at most 2 retries
    assert "Moon" not in a.text and any("Moon" in r.claim.text for r in a.removed)


def test_insufficient_evidence_abstains(ctx):
    a = ctx.qa.ask("default", "What is the best pizza recipe in Naples?", log_to_db=False)
    assert a.abstained and "not contain enough evidence" in a.text and not a.citations


def test_verification_off_returns_unverified_answer(ctx, papers):
    a = ctx.qa.ask("default", "Which optimizer is used?", [papers["paper_a"].id], verify=False, log_to_db=False)
    assert not a.verified and all(r.label == "Not verified" for r in a.results)
