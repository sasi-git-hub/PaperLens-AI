# Experiment results (2026-10-30T21:52:40)

24 questions (19 answerable), k=5, generator=`local`, embeddings=`sentence-transformers`, reranker=`cross-encoder`, verifier=`NLI cross-encoder + number/entity checks`.

## Retrieval

| Exp | precision@k | recall@k | mrr | ndcg@k | hit@k |
|---|---|---|---|---|---|
| A | 0.0632 | 0.1992 | 0.1974 | 0.1663 | 0.2632 |
| B | 0.1579 | 0.6917 | 0.3895 | 0.4404 | 0.7368 |
| C | 0.1263 | 0.4624 | 0.2895 | 0.3065 | 0.5263 |
| D | 0.1579 | 0.6203 | 0.4079 | 0.4442 | 0.6842 |
| E | 0.1579 | 0.6203 | 0.4079 | 0.4442 | 0.6842 |

## Answer quality

| Exp | correctness_keyword_recall | correct_full_match | faithfulness | context_relevance | citation_accuracy | unsupported_claim_rate | hallucination_rate_answers | strict_ungrounded_claim_rate | abstain_rate_on_answerable | abstain_rate_on_unanswerable |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.2105 | 0.1053 | 0.8986 | 0.2298 | 0.1579 | 0.0938 | 0.1304 | 0.0609 | 0.0 | 0.2 |
| B | 0.6053 | 0.5263 | 0.9783 | 0.2491 | 0.2 | 0.0278 | 0.0435 | 0.0942 | 0.0 | 0.2 |
| C | 0.4737 | 0.4211 | 0.9201 | 0.2614 | 0.1429 | 0.1111 | 0.2083 | 0.0278 | 0.0 | 0.0 |
| D | 0.5789 | 0.4737 | 0.9783 | 0.3088 | 0.2632 | 0.0294 | 0.0435 | 0.0 | 0.0 | 0.2 |
| E | 0.4737 | 0.4211 | 1.0 | 0.3088 | 0.375 | 0.0 | 0.0 | 0.0 | 0.1579 | 0.8 |

## Performance

| Exp | retrieval_ms_mean | total_ms_mean | total_ms_p95 | peak_rss_mb |
|---|---|---|---|---|
| A | 10.1979 | 4155.3705 | 7125.0 | 1943.2 |
| B | 0.654 | 4507.3701 | 8044.9 | 1943.2 |
| C | 22.2955 | 7408.929 | 16913.6 | 1943.2 |
| D | 99.5782 | 4154.0971 | 6627.8 | 1943.2 |
| E | 118.7457 | 5439.3458 | 9909.6 | 1943.2 |
