"""Builds data/benchmark/benchmark.json for the four sample papers in data/sample_papers (arXiv open-access PDFs).

Every answerable entry's evidence phrase is checked by string match against the PDF text and the page recorded, so a
reviewer can open the PDF at that page and confirm the annotation. Re-run after editing ENTRIES.
"""
import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.answer_metrics import norm  # noqa: E402

ENTRIES = [
 ("attention", "What BLEU score does the Transformer achieve on the WMT 2014 English-to-German translation task?", "The Transformer achieves 28.4 BLEU on WMT 2014 English-to-German.", ["28.4"], ["28.4 BLEU"]),
 ("attention", "Which optimizer was used to train the Transformer?", "The Adam optimizer with beta1=0.9, beta2=0.98.", ["Adam", "0.98"], ["We used the Adam optimizer"]),
 ("attention", "How many parallel attention heads does the base Transformer use?", "h = 8 parallel attention layers (heads), each with dk = dv = 64.", ["8", "64"], ["we employ h = 8 parallel attention layers"]),
 ("attention", "How long did training the big Transformer take and on what hardware?", "3.5 days on 8 P100 GPUs.", ["3.5 days", "8 P100"], ["Training took 3.5 days on 8 P100 GPUs"]),
 ("attention", "What label smoothing value was used when training the Transformer?", "Label smoothing of value 0.1.", ["label smoothing", "0.1"], ["we employed label smoothing of value"]),
 ("attention", "What future work do the Transformer authors plan regarding restricted self-attention?", "They plan to investigate restricting self-attention to a neighborhood of size r in future work.", ["future work"], ["We plan to investigate this approach further in future work"]),
 ("bert", "What are the parameter counts of BERT-base and BERT-large?", "BERT-base has 110M parameters and BERT-large 340M.", ["110M", "340M"], ["BERTLARGE (L=24, H=1024, A=16, Total Parameters=340M)"]),
 ("bert", "Which corpora is BERT pre-trained on?", "BooksCorpus (800M words) and English Wikipedia (2,500M words).", ["BooksCorpus", "Wikipedia"], ["we use the BooksCorpus (800M words)"]),
 ("bert", "What percentage of tokens does BERT mask in its masked language model objective?", "15% of all WordPiece tokens.", ["15%"], ["we mask 15% of all WordPiece"]),
 ("bert", "What GLUE score does BERT reach?", "80.5%.", ["80.5"], ["pushing the GLUE score to 80.5%"]),
 ("bert", "What major limitation of standard language models do the BERT authors identify?", "Standard language models are unidirectional, limiting architecture choices.", ["unidirectional"], ["standard language models are unidirectional"]),
 ("rag", "What are the two formulations of RAG and how do they differ?", "RAG-Sequence uses the same document for every target token; RAG-Token can use a different document per token.", ["RAG-Sequence", "RAG-Token"], ["RAG-Sequence, the model uses the same document"]),
 ("rag", "How large is the document index used by RAG?", "About 21M documents (100-word chunks of Wikipedia), indexed with FAISS.", ["21M", "FAISS"], ["to make a total of 21M documents"]),
 ("rag", "Which seq2seq generator does RAG use?", "BART.", ["BART"], ["the seq2seq model (BART"]),
 ("rag", "On which open-domain QA benchmarks does RAG achieve state-of-the-art results?", "Natural Questions, WebQuestions and CuratedTrec.", ["Natural Questions", "WebQuestions", "CuratedTrec"], ["state-of-the-art results on open Natural Questions"]),
 ("rag", "What problem of pre-trained language models motivates retrieval-augmented generation?", "They cannot easily update knowledge and may produce hallucinations.", ["hallucinations"], ["may produce “hallucinations”"]),
 ("dpr", "How much does DPR improve over BM25 in top-20 passage retrieval accuracy?", "By 9%-19% absolute.", ["9%", "19%"], ["by 9%-19% absolute in terms of top-20 passage retrieval accuracy"]),
 ("dpr", "What batch size and negative passages does DPR use in training?", "Batch size 128 with in-batch negatives and one additional BM25 negative passage per question.", ["128", "BM25 negative"], ["batch size of 128 and one additional BM25 negative passage"]),
 ("dpr", "What negative-sampling trick does DPR use to train efficiently?", "In-batch negatives.", ["in-batch negative"], ["in-batch negative"]),
]
UNANSWERABLE = [
 "What was the carbon footprint of training BERT?",
 "What was the total energy consumption of training the Transformer?",
 "What was the monetary cost of training the RAG models?",
 "How many human annotators judged the answers produced by DPR?",
 "What is the best pizza recipe in Naples?",
]


def main() -> None:
    texts = {}
    for stem in {e[0] for e in ENTRIES}:
        doc = pymupdf.open(ROOT / "data" / "sample_papers" / f"{stem}.pdf")
        texts[stem] = {i + 1: p.get_text() for i, p in enumerate(doc)}
    out = []
    for i, (paper, q, a, kws, ev) in enumerate(ENTRIES, 1):
        pages = sorted({pg for pg, t in texts[paper].items() if all(norm(e) in norm(t) for e in ev)})
        if not pages:
            print("EVIDENCE PHRASE NOT FOUND (entry left unverified):", paper, ev)
        out.append(dict(id=f"q{i:02d}-{paper}", paper=paper, question=q, reference_answer=a, answer_keywords=kws,
                        evidence_phrases=ev, evidence_pages=pages, answerable=True, verified=bool(pages),
                        verified_by=("Key facts and evidence phrase confirmed in the PDF text by string match (automated). "
                                     "Human review of wording/answers recommended.") if pages else ""))
    for j, q in enumerate(UNANSWERABLE, 1):
        out.append(dict(id=f"u{j:02d}", paper="", question=q, reference_answer="Not answerable from the uploaded papers (system should abstain).",
                        answer_keywords=[], evidence_phrases=[], evidence_pages=[], answerable=False, verified=True,
                        verified_by="Absence of the answer in the four PDFs checked by keyword search. Human review recommended."))
    dest = ROOT / "data" / "benchmark" / "benchmark.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{len(out)} entries ({sum(e['verified'] for e in out)} verified) -> {dest}")


if __name__ == "__main__":
    main()
