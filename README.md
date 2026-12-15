# PaperLens AI
**Enhancing Scholarly Information Access through Hybrid Semantic Retrieval and Hallucination-Aware Generative Language Modeling**

Upload research-paper PDFs, ask questions, compare papers, extract limitations and discover potential research gaps — with
answers grounded in **hybrid retrieval (BM25 + dense + RRF + cross-encoder)**, **claim-level evidence verification**, and
**page-accurate citations**. When the papers don't contain the answer, PaperLens says so instead of guessing.

```
PDF ─► validate ─► column-aware text + headings + tables + figures (+OCR) ─► page-bounded chunks ─► SQLite + vector store
Question ─► BM25 ┐
                 ├─ weighted RRF ─► cross-encoder rerank ─► evidence gate ─► LLM (STATED / INFERRED claims)
        dense ───┘                                                              │
                  ┌──── unsupported claims (≤ N retries) ◄── claim verifier (NLI + number/entity checks) ◄─┘
                  └─► final answer = supported claims only, each cited to PDF page + passage (audited)
```
Architecture diagram and module map: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). IEEE-style methodology: [docs/METHODOLOGY_IEEE.md](docs/METHODOLOGY_IEEE.md).

## 1. Setup
Requires Python 3.10+ (developed on 3.14, macOS).
```bash
cd PaperLens-AI
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: add API keys / choose provider
# optional OCR for scanned PDFs:   brew install tesseract      (Ubuntu: sudo apt install tesseract-ocr)
streamlit run app.py
```

### Deploy free on Streamlit Community Cloud

Community Cloud deploys from a GitHub repository. Create a private GitHub repo (recommended) with the contents of this
folder at its root, push it, then create an app at [share.streamlit.io](https://share.streamlit.io) with `app.py` as the
entrypoint. Paste `.streamlit/secrets.toml.example` into the app's Secrets settings and replace its password before
sharing the URL; this protects the shared workspace and disables the largest NLI model to reduce memory use. Keep
provider API keys in Secrets too, never in Git.

The free service has limited resources, sleeps after inactivity, and does not guarantee persistence for files created
at runtime. Uploaded PDFs, the SQLite database, and generated indexes may disappear after a restart or redeploy. Use it
as a demo workspace rather than long-term storage. See Streamlit's [resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#resource-limits)
and [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

First run downloads (once, from Hugging Face): MiniLM embeddings (~90 MB), MS MARCO cross-encoder (~90 MB), DeBERTa NLI (~570 MB).
The optional local generator `google/flan-t5-base` is ~1 GB and downloads the first time you select provider **local**.

### LLM providers (all optional — the app tells you which is active and why)
| Provider | How to enable | Notes |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` (model via `ANTHROPIC_MODEL`) | strongest; also used for figure Q&A (vision) |
| `openai` | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` / `OPENAI_MODEL` | any OpenAI-compatible server (LM Studio, vLLM…) |
| `ollama` | run `ollama serve`, `ollama pull llama3.1` | local, private |
| `local` | choose it in **Settings** (downloads flan-t5-base) | CPU, small & weak → verification matters most |
| `extractive` | always available | returns verbatim evidence sentences, no synthesis |

`LLM_PROVIDER=auto` picks the first available in that order (local only if already downloaded). If a requested provider is
missing a key or server, the UI shows the reason and the fallback in use.

## 2. Using it (sidebar pages)
1. **Home Dashboard** – counts, latency/faithfulness charts, recent activity, and live status of every component.
2. **Upload Research Papers** – multi-PDF upload with validation, duplicate detection, warnings (e.g. OCR unavailable).
3. **My Research Library** – metadata, abstract, detected sections, page previews, delete.
4. **Research Paper Chat** – answers with per-claim *Supported / Partially Supported / Unsupported* labels, removed-claim list, clickable citations that show the passage **and the original PDF page with the cited text highlighted**.
5. **Hybrid Retrieval Explorer** – tune top-k, RRF constant, per-retriever weights, reranking; see each stage and how ranks move.
6. **Multi-Paper Comparison** – objectives, methods, algorithms, datasets, metrics, results, limitations, future work; missing = “Not reported”; CSV export; evidence per cell.
7. **Research Limitation Analyzer** – stated limitations/future work per paper with pages + recurring themes.
8. **Research Gap Discovery** – evidence-linked *potential* gaps (never claims of novelty).
9. **Figure and Table Analysis** – extracted tables (markdown) and figure crops with captions/pages; table and figure Q&A (vision model if configured, otherwise disclosed limitation).
10. **Evaluation Dashboard** – run experiments A–E, view saved results/charts, build and verify benchmark entries.
11. **Settings** – provider status, parameters (retrieval, thresholds, retries), workspaces.

Workspaces (sidebar selector) isolate papers, indexes and history.

## 3. Evaluation (experiments A–E)
```bash
python -m evaluation.run_experiments --provider local          # ~35-45 min on a laptop CPU with flan-t5-base
python -m evaluation.run_experiments --provider extractive --max-questions 6   # quick smoke run
```
Writes `evaluation/results/run_<time>.json`, `latest.json`, `latest.md`. Sample benchmark: `data/benchmark/benchmark.json`
(rebuild with `python evaluation/build_sample_benchmark.py`). For your own papers use *Evaluation Dashboard → Benchmark workflow*:
the system drafts candidate Q/A from your papers, **you** verify them against the PDF, and only verified entries are used.

## Results (real run, `evaluation/results/run_20261030_220553.json`)
Setup: 4 arXiv papers, 24 questions (19 answerable + 5 unanswerable), K=5, generator = local `flan-t5-base` (small and weak), embeddings MiniLM, cross-encoder MS-MARCO, NLI DeBERTa-v3-small.

**Retrieval**

| Config | P@5 | R@5 | MRR | nDCG@5 | Hit@5 |
|---|---|---|---|---|---|
| A · Dense-only RAG | 0.063 | 0.199 | 0.197 | 0.166 | 0.263 |
| B · BM25-only RAG | 0.158 | 0.692 | 0.390 | 0.440 | 0.737 |
| C · Hybrid (BM25+dense, RRF) | 0.126 | 0.462 | 0.289 | 0.306 | 0.526 |
| D · Hybrid + cross-encoder rerank | 0.158 | 0.620 | 0.408 | 0.444 | 0.684 |
| E · Proposed: D + verification + abstention | 0.158 | 0.620 | 0.408 | 0.444 | 0.684 |

**Answer quality**

| Config | Correctness (key-fact recall) | Full match | Faithfulness* | Citation acc. | Unsupported-claim rate | Answers with ≥1 unsupported claim | Abstain on answerable | Abstain on unanswerable |
|---|---|---|---|---|---|---|---|---|
| A · Dense-only RAG | 0.210 | 0.105 | 0.899 | 0.158 | 0.094 | 0.130 | 0.000 | 0.200 |
| B · BM25-only RAG | 0.605 | 0.526 | 0.978 | 0.200 | 0.028 | 0.043 | 0.000 | 0.200 |
| C · Hybrid (BM25+dense, RRF) | 0.474 | 0.421 | 0.920 | 0.143 | 0.111 | 0.208 | 0.000 | 0.000 |
| D · Hybrid + cross-encoder rerank | 0.579 | 0.474 | 0.978 | 0.263 | 0.029 | 0.043 | 0.000 | 0.200 |
| E · Proposed: D + verification + abstention | 0.474 | 0.421 | 1.000 | 0.375 | 0.000 | 0.000 | 0.158 | 0.800 |

\*Faithfulness is judged by the same NLI-verifier family E uses to filter claims, so E's value is optimistic by construction. The strict ungrounded-claim rate (numbers/names appearing nowhere in the papers) was 0.06 / 0.09 / 0.03 / 0.00 / 0.00 for A–E.

**Latency** (separate clean pass, 10 answerable questions, machine otherwise idle; `latency_clean.json`)

| Config | Retrieval (ms) | Total mean (ms) | Total p95 (ms) |
|---|---|---|---|
| A · Dense-only RAG | 15.8 | 4376 | 6025 |
| B · BM25-only RAG | 1.0 | 5786 | 10058 |
| C · Hybrid (BM25+dense, RRF) | 9.4 | 5420 | 8734 |
| D · Hybrid + cross-encoder rerank | 103.6 | 5311 | 8009 |
| E · Proposed: D + verification + abstention | 134.0 | 7051 | 11336 |

Indexing (350 passages): parse+chunk 22.1 s for 4 PDFs; embeddings 2.125 s (164.7 passages/s); BM25 0.024 s. (Peak RSS is a process-wide high-water mark, ≈1.6–1.9 GB with all models loaded, so it is not comparable across configurations.)

### What the results actually say
- **Hybrid-RRF did *not* beat BM25 here** (recall@5 0.46 vs 0.69). Gold relevance is lexical (evidence phrases, numbers, model names) and MiniLM dense retrieval was weakest (0.20); equal-weight RRF let it dilute BM25. Cross-encoder reranking recovered most of the gap (0.62) and gave the best MRR/nDCG (0.41/0.44). The BM25-weight in *Settings → RRF* was not tuned; doing so is the obvious next experiment.
- **The proposed system's gain is safety, not accuracy.** E eliminated unsupported claims in the answers it gave (0.00), had the best citation accuracy (0.38 vs ≤0.26), and refused 80% of the unanswerable questions (the other configurations: 0–20%). It paid for this by also refusing 0.16 of answerable questions, so key-fact correctness (0.47) is below BM25-only (0.61) and D (0.58). Verification added ≈1.7 s mean latency over D on the clean pass.
- **Statistical caveat:** 19 answerable questions and 20–45 claims per configuration. Differences of a few claims (e.g. unsupported rate 0.09 vs 0.03) are not significant; no confidence intervals are claimed. Absolute correctness is low mainly because the generator is a small local model; a stronger LLM would change the picture and has not been tested here.


## 4. Tests
```bash
python -m pytest -q          # 77 tests: PDF, retrieval, citations, verification, integration, all 11 Streamlit pages
```

## 5. Project layout
```
app.py  config.py  requirements.txt  .env.example
backend/    pdf_processor chunking metadata_manager embeddings bm25_retriever vector_retriever hybrid_retriever reranker
            llm_generator claim_extractor evidence_verifier citation_manager qa_pipeline research_analyzer
            paper_comparator gap_discovery multimodal_processor services
database/   db_manager models          frontend/  one module per page + components.py + styles.css
evaluation/ benchmark retrieval_metrics answer_metrics citation_metrics experiment_runner run_experiments results/
tests/      docs/      data/sample_papers (4 arXiv PDFs)   data/benchmark   storage/ vector_store/ logs/ (created at runtime)
```

## 6. Troubleshooting & design notes
- **FAISS is opt-in** (`PAPERLENS_USE_FAISS=1`). On macOS its OpenMP runtime collides with PyTorch (`OMP: Error #15`, hard crash when the local LLM generates). Default is exact numpy cosine search — identical results at this scale.
- **Scanned PDFs** need the Tesseract binary. Without it, such pages are skipped *with a visible warning*; OCR code paths are implemented but could not be exercised on the development machine (no Tesseract installed).
- **Table extraction:** cell text is read from each cell's bounding box (PyMuPDF's own text join was found to scramble decimals such as `91.5` → `915 .`). Tables without ruling lines use a pdfplumber fallback that is quality-checked and flagged “layout-inferred”; otherwise only the caption is kept and the UI says the structure was not extracted.
- **Metadata** (year, authors) are heuristics; titles/abstracts are reliable on standard layouts.
- Logs: `logs/paperlens.log`. Data: `storage/paperlens.sqlite`, `storage/pdfs/`, `vector_store/`.

## 7. Known limitations (read before relying on results)
- Verification measures *entailment by the retrieved text*, not scientific truth. Subtle paraphrase errors can pass; a weak NLI model can reject correct paraphrases.
- The extractive fallback cannot tell that a topic is covered but the *specific* fact is missing; use an LLM provider for that.
- Figure interpretation requires a vision-capable provider; otherwise only captions and referencing text are used (and the UI says so).
- Gap suggestions are templated/LLM-assisted *hypotheses* from the uploaded papers only.
- The bundled benchmark is small (4 papers, 24 questions); its “verified” flag means *machine-checked against the PDF text* — please review the questions yourself.
