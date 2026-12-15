# PaperLens AI — Architecture

```mermaid
flowchart LR
    subgraph UI[Streamlit UI - 11 pages]
      U1[Upload / Library] --- U2[Chat] --- U3[Retrieval Explorer] --- U4[Compare / Limitations / Gaps] --- U5[Figures & Tables] --- U6[Evaluation / Settings]
    end
    UI --> SVC[AppContext - backend/services.py]
    subgraph ING[Ingestion]
      PDF[pdf_processor: validate, column-aware text, headings,<br/>tables, figures, OCR] --> CH[chunking: page-bounded, section-aware] --> DB[(SQLite: sessions, papers, chunks, QA log)]
    end
    SVC --> ING
    subgraph RET[Hybrid retrieval]
      BM[BM25] --> RRF[Weighted Reciprocal Rank Fusion]
      DV[Dense: Sentence-Transformers<br/>persisted vector store] --> RRF --> CE[Cross-Encoder rerank]
    end
    DB --> RET
    subgraph GEN[Hallucination-aware answering]
      GATE[Evidence gate] --> LLM[LLM provider<br/>Claude / OpenAI-compat / Ollama / local flan-t5 / extractive]
      LLM --> CLM[Claim extractor<br/>stated vs inferred] --> VER[Evidence verifier<br/>NLI + number/entity checks]
      VER -- unsupported claims as feedback, max N retries --> LLM
      VER --> CIT[Citation manager<br/>PDF page + passage + audit]
    end
    RET --> GEN
    GEN --> ANS[Answer: only supported claims, cited, with verification report]
    DB --> ANA[research_analyzer / paper_comparator / gap_discovery / multimodal_processor]
    RET --> ANA
```

## Data flow for one question
1. **Retrieve** — BM25 top-k and dense top-k over page-bounded passages → weighted RRF → cross-encoder rerank → final-k.
2. **Gate** — abstain if no passage is relevant (best reranker score < 0.005) or evidence is weak and query terms are not covered.
3. **Generate** — provider is told to answer only from numbered passages as `STATED:` / `INFERRED:` bullets.
4. **Verify each claim** — candidate evidence = passages the model cited + passages it saw + fresh retrieval *for the claim*; NLI entailment (plus number/entity checks) decides Supported / Partially Supported / Unsupported.
5. **Correct (bounded)** — unsupported claims are fed back for regeneration at most `max_retries` times.
6. **Finalise** — unsupported or off-topic claims are removed; citations are built *from the evidence that supports each claim* and audited (`CitationManager.check`). If nothing survives, the system abstains.

## Module map
| Folder | Contents |
|---|---|
| `backend/` | pdf_processor, chunking, metadata_manager (ingest/dedupe), embeddings, bm25_retriever, vector_retriever, hybrid_retriever, reranker, llm_generator, claim_extractor, evidence_verifier, citation_manager, qa_pipeline, research_analyzer, paper_comparator, gap_discovery, multimodal_processor, services |
| `database/` | SQLite schema + `Database` class (sessions, papers, chunks, QA log, settings, eval runs, activity) |
| `frontend/` | one module per page + `components.py` + `styles.css` |
| `evaluation/` | benchmark, retrieval/answer/citation metrics, experiment runner + CLI, `results/` |
| `tests/` | unit + integration tests (55) |
