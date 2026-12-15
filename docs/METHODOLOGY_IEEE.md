# Enhancing Scholarly Information Access through Hybrid Semantic Retrieval and Hallucination-Aware Generative Language Modeling

*Methodology document in IEEE-paper structure. Sections marked (see Section V) are filled from the saved experiment files in `evaluation/results/`; no value in this document was entered by hand.*

## Abstract
Researchers increasingly query collections of papers with retrieval-augmented generation (RAG), but vector-only retrieval misses exact terms (numbers, model names, dataset identifiers) and generators may state unsupported facts while attaching plausible citations. PaperLens AI combines BM25 and dense retrieval with weighted Reciprocal Rank Fusion and cross-encoder reranking, and adds a claim-level evidence verifier that checks every generated claim against the papers, removes unsupported claims after a bounded correction loop, and cites only the evidence that supports each claim with its original PDF page. We evaluate five configurations (dense-only, BM25-only, hybrid, hybrid+rerank, and the full system) on a human-verifiable benchmark built from open-access papers. (see Section V)

**Index Terms** — retrieval-augmented generation, hybrid retrieval, reciprocal rank fusion, hallucination detection, natural language inference, scholarly question answering.

## I. Introduction
Scholarly question answering demands (i) high recall on terminology-heavy text, (ii) factual precision, and (iii) verifiable provenance down to a page. Dense retrievers generalise semantically but are weak on rare tokens; lexical retrievers show the opposite profile [Robertson & Zaragoza 2009; Karpukhin et al. 2020; Thakur et al. 2021]. Generators can hallucinate even with retrieved context [Ji et al. 2023], and generated citations often fail to support their sentences [Liu et al. 2023; Gao et al. 2023]. This work targets these three gaps in one system.

Contributions: (1) a page-accurate ingestion and indexing pipeline for PDF papers, including tables and figures; (2) a hybrid retrieval stack with configurable fusion and reranking; (3) a claim-level verification and correction loop with explicit abstention; (4) a reproducible evaluation protocol with a human-verifiable benchmark workflow.

## II. Related Work
*BM25* [Robertson & Zaragoza 2009]; *dense retrieval* [Karpukhin et al. 2020; Reimers & Gurevych 2019]; *rank fusion* [Cormack et al. 2009]; *RAG* [Lewis et al. 2020]; *hallucination surveys* [Ji et al. 2023]; *atomic-fact evaluation* [Min et al. 2023]; *NLI for consistency* [Laban et al. 2022]; *RAG evaluation* [Es et al. 2023]; *citation evaluation* [Gao et al. 2023; Liu et al. 2023].

## III. System Design
See `docs/ARCHITECTURE.md`.

### A. Ingestion
PDFs are validated (header, size, encryption, page count, repairability). Text is read with PyMuPDF, ordered column-aware, cleaned of running headers/footers and rotated watermarks, and headings are detected from font size/weight and numbering. A chunk never crosses a page, so each passage has an exact **physical PDF page** and, where defined, the printed page label (e.g., roman-numeral front matter). Tables are read cell-by-cell from detected grids (PyMuPDF), with a pdfplumber layout fallback guarded by quality checks; figures are cropped to images and linked to captions. Scanned pages are OCR'd with Tesseract when available and flagged otherwise. Files are de-duplicated by SHA-256 (per workspace).

### B. Hybrid retrieval
Let $r_b(d)$ and $r_v(d)$ be the 1-based ranks of passage $d$ in the BM25 and dense lists (top-$k_b$, top-$k_v$). Weighted RRF:

$$\mathrm{RRF}(d)=\frac{w_b}{c+r_b(d)}+\frac{w_v}{c+r_v(d)},\qquad c=60 \text{ (configurable)}.$$

The top $\max(3K,15)$ fused passages are re-scored by a cross-encoder (MS MARCO MiniLM-L6) and cut to $K$.
BM25 uses $k_1=1.5,\;b=0.75$. Dense vectors use all-MiniLM-L6-v2 (cosine), persisted per workspace and updated incrementally.

### C. Hallucination-aware generation
*Evidence gate.* Abstain if the best reranker score $<0.005$, or $<0.03$ with IDF-weighted query-term coverage $<0.25$ (thresholds calibrated on in- vs out-of-domain queries; see `docs/` notes in the README).
*Generation.* The provider must output `STATED` and `INFERRED` bullet claims, each citing passage numbers, using only the passages.
*Claim verification.* For claim $c$ and candidate passage $p$ (cited, seen, or freshly retrieved for $c$) the support score is
$$s(c,p)=\big(0.85\,P_{\text{entail}}(p\Rightarrow c)+0.15\,h(c,p)\big)\cdot\Big(1-0.6\tfrac{|N_c\setminus N_p|}{|N_c|}\Big)\Big(1-0.5\tfrac{|E_c\setminus E_p|}{|E_c|}\Big)$$
with $h=0.65\,\text{lexical overlap}+0.35\,\cos$, $N$ numbers and $E$ named entities. $P_{\text{entail}}$ is from `nli-deberta-v3-small` (max over the passage and its best-matching sentence); short noun-phrase answers use span containment instead. A claim is *Supported* if $\max_p s\ge0.60$, *Partially Supported* if $\ge0.35$, otherwise *Unsupported*; strong contradiction forces Unsupported.
*Correction.* Unsupported claims are returned as negative feedback for up to $R$ regenerations ($R=2$ default). Remaining unsupported and off-topic claims (question–claim relevance $<0.01$) are removed. If no claim survives, the system abstains.
*Citations.* Built only from evidence that supports a claim, de-duplicated, and audited against the database (page, paper, verbatim snippet).

### D. Analysis modules
Evidence-linked aspect extraction (objective, methods, algorithms, datasets, metrics, results, limitations, future work, contributions) uses retrieval + cue patterns, or an LLM constrained to the passages and then claim-verified; missing information is reported as "Not reported". Research-gap discovery clusters limitation/future-work statements across papers, contrasts datasets/metrics/algorithms, and emits *potential* gaps with attached evidence, explicitly not claims of global novelty.

## IV. Experimental Setup
**Corpus.** Four open-access arXiv papers (`data/sample_papers/`): Vaswani et al. 2017; Devlin et al. 2019; Lewis et al. 2020; Karpukhin et al. 2020. **Benchmark.** 24 questions (19 answerable, 5 unanswerable), each with gold key facts and a verbatim evidence phrase whose presence and PDF page were machine-checked (`evaluation/build_sample_benchmark.py`). Human review is still recommended (field `verified_by`). A candidate-generation + review workflow supports new corpora.
**Configurations.** A: dense-only; B: BM25-only; C: hybrid (RRF); D: hybrid + rerank; E: full system (D + gate + verification + correction). Same generator, $K=5$.
**Metrics.**
- Retrieval: Precision@K, Recall@K (relevant = passage containing a gold evidence phrase in the right paper), MRR, nDCG@K, Hit@K.
- Answer: correctness (gold key-fact recall; also full-match rate), faithfulness (mean of Supported=1, Partial=0.5 over final claims, judged by the verifier against the gold passages + retrieved context), context relevance (graded gold-phrase/keyword presence in retrieved passages), citation accuracy (cited passages that are gold), unsupported-claim rate, answer-level hallucination rate (answers with ≥1 unsupported claim), and a strict *ungrounded-claim rate* (claims whose numbers/entities occur nowhere in the corpus).
- Performance: retrieval and total latency (mean, p95), indexing time, peak RSS.

## V. Results
Real run `evaluation/results/run_20261030_220553.json` (generator: flan-t5-base; 24 questions: 19 answerable, 5 unanswerable; K=5). Latency from the separate clean pass `latency_clean.json`.

**TABLE I — Retrieval**

| Config | P@5 | R@5 | MRR | nDCG@5 | Hit@5 |
|---|---|---|---|---|---|
| A · Dense-only RAG | 0.063 | 0.199 | 0.197 | 0.166 | 0.263 |
| B · BM25-only RAG | 0.158 | 0.692 | 0.390 | 0.440 | 0.737 |
| C · Hybrid (BM25+dense, RRF) | 0.126 | 0.462 | 0.289 | 0.306 | 0.526 |
| D · Hybrid + cross-encoder rerank | 0.158 | 0.620 | 0.408 | 0.444 | 0.684 |
| E · Proposed: D + verification + abstention | 0.158 | 0.620 | 0.408 | 0.444 | 0.684 |

**TABLE II — Answer quality**

| Config | Correctness (key-fact recall) | Full match | Faithfulness* | Citation acc. | Unsupported-claim rate | Answers with ≥1 unsupported claim | Abstain on answerable | Abstain on unanswerable |
|---|---|---|---|---|---|---|---|---|
| A · Dense-only RAG | 0.210 | 0.105 | 0.899 | 0.158 | 0.094 | 0.130 | 0.000 | 0.200 |
| B · BM25-only RAG | 0.605 | 0.526 | 0.978 | 0.200 | 0.028 | 0.043 | 0.000 | 0.200 |
| C · Hybrid (BM25+dense, RRF) | 0.474 | 0.421 | 0.920 | 0.143 | 0.111 | 0.208 | 0.000 | 0.000 |
| D · Hybrid + cross-encoder rerank | 0.579 | 0.474 | 0.978 | 0.263 | 0.029 | 0.043 | 0.000 | 0.200 |
| E · Proposed: D + verification + abstention | 0.474 | 0.421 | 1.000 | 0.375 | 0.000 | 0.000 | 0.158 | 0.800 |

**TABLE III — Latency (ms)**

| Config | Retrieval (ms) | Total mean (ms) | Total p95 (ms) |
|---|---|---|---|
| A · Dense-only RAG | 15.8 | 4376 | 6025 |
| B · BM25-only RAG | 1.0 | 5786 | 10058 |
| C · Hybrid (BM25+dense, RRF) | 9.4 | 5420 | 8734 |
| D · Hybrid + cross-encoder rerank | 103.6 | 5311 | 8009 |
| E · Proposed: D + verification + abstention | 134.0 | 7051 | 11336 |

### Discussion
- **Hybrid-RRF did *not* beat BM25 here** (recall@5 0.46 vs 0.69). Gold relevance is lexical (evidence phrases, numbers, model names) and MiniLM dense retrieval was weakest (0.20); equal-weight RRF let it dilute BM25. Cross-encoder reranking recovered most of the gap (0.62) and gave the best MRR/nDCG (0.41/0.44). The BM25-weight in *Settings → RRF* was not tuned; doing so is the obvious next experiment.
- **The proposed system's gain is safety, not accuracy.** E eliminated unsupported claims in the answers it gave (0.00), had the best citation accuracy (0.38 vs ≤0.26), and refused 80% of the unanswerable questions (the other configurations: 0–20%). It paid for this by also refusing 0.16 of answerable questions, so key-fact correctness (0.47) is below BM25-only (0.61) and D (0.58). Verification added ≈1.7 s mean latency over D on the clean pass.
- **Statistical caveat:** 19 answerable questions and 20–45 claims per configuration. Differences of a few claims (e.g. unsupported rate 0.09 vs 0.03) are not significant; no confidence intervals are claimed. Absolute correctness is low mainly because the generator is a small local model; a stronger LLM would change the picture and has not been tested here.

## VI. Threats to Validity
1. **Small corpus/benchmark** (4 papers, 24 questions): differences between configurations are indicative, not statistically established; no confidence intervals are claimed.
2. **Judge circularity:** the verifier that filters claims in E is of the same family as the judge used to score faithfulness. The strict ungrounded-claim rate and gold-based citation accuracy are independent of it; faithfulness for E should be read as optimistic.
3. **Lexical gold relevance:** passages are relevant if they contain the gold phrase; semantically correct passages worded differently count as non-relevant, penalising dense retrieval.
4. **Generator strength:** the reported run used a small local model (flan-t5-base); conclusions about verification benefits may differ for stronger LLMs, which hallucinate less but cite less reliably.
5. **Gate calibration** used a handful of in-/out-of-domain queries.

## VII. Limitations
OCR requires the Tesseract binary (not exercised in the reported run); figure understanding needs a vision-capable provider; table extraction can merge multi-line cells; the year/author metadata are heuristics; verification judges entailment, not scientific correctness.

## VIII. Reproducibility
`python -m evaluation.run_experiments --provider local` regenerates the results from the PDFs; raw per-question outputs are saved in the JSON. Library versions and platform are recorded in `meta`.

## References
[1] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Found. Trends Inf. Retr.*, 2009.
[2] V. Karpukhin et al., "Dense passage retrieval for open-domain question answering," *EMNLP*, 2020.
[3] N. Reimers and I. Gurevych, "Sentence-BERT," *EMNLP-IJCNLP*, 2019.
[4] G. Cormack, C. Clarke, S. Buettcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," *SIGIR*, 2009.
[5] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," *NeurIPS*, 2020.
[6] Z. Ji et al., "Survey of hallucination in natural language generation," *ACM Comput. Surv.*, 2023.
[7] S. Min et al., "FActScore: Fine-grained atomic evaluation of factual precision in long form text generation," *EMNLP*, 2023.
[8] P. Laban et al., "SummaC: Re-visiting NLI-based models for inconsistency detection in summarization," *TACL*, 2022.
[9] S. Es et al., "RAGAS: Automated evaluation of retrieval augmented generation," 2023.
[10] T. Gao et al., "Enabling large language models to generate text with citations," *EMNLP*, 2023.
[11] N. Liu et al., "Evaluating verifiability in generative search engines," *Findings of EMNLP*, 2023.
[12] N. Thakur et al., "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," *NeurIPS Datasets & Benchmarks*, 2021.
