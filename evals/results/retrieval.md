# Retrieval evaluation

30 answerable questions over 10 documents (40 chunks of 1024 characters). Embeddings: `BAAI/bge-small-en-v1.5`, reranker: `ms-marco-MiniLM-L-12-v2`. Each mode returns 8 passages; the app sends the top 4 to the LLM. Run on 2026-12-05, commit `2d6828f`.

| Mode | hit@1 | hit@4 | recall@4 | recall@8 | mrr | ndcg@4 | latency_p50_ms | latency_p95_ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.700 | 0.967 | 0.967 | 0.967 | 0.792 | 0.835 | 0.030 | 0.040 |
| vector | 0.667 | 0.967 | 0.967 | 1.000 | 0.799 | 0.839 | 3.750 | 5.250 |
| hybrid | 0.733 | 0.967 | 0.967 | 1.000 | 0.840 | 0.869 | 3.980 | 5.660 |
| vector+rerank | 0.800 | 1.000 | 1.000 | 1.000 | 0.878 | 0.911 | 101.0 | 126.8 |
| hybrid+rerank | 0.767 | 1.000 | 1.000 | 1.000 | 0.861 | 0.898 | 118.6 | 154.6 |

## By question type (hybrid+rerank if available, else hybrid)

| Type | Questions | hit@4 | recall@4 | MRR |
| --- | ---: | ---: | ---: | ---: |
| fact | 10 | 1.000 | 1.000 | 0.775 |
| paraphrase | 8 | 1.000 | 1.000 | 0.823 |
| keyword | 6 | 1.000 | 1.000 | 1.000 |
| multi_hop | 6 | 1.000 | 1.000 | 0.917 |

Questions with no relevant passage in the top 4 (hybrid+rerank): none.
