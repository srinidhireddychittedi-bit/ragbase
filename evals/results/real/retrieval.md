# Retrieval evaluation: real dataset

4 answerable questions over 10 documents (1542 chunks of 1024 characters). Embeddings: `BAAI/bge-small-en-v1.5`, reranker: `ms-marco-MiniLM-L-12-v2`. Each mode returns 8 passages; the app sends the top 4 to the LLM. Run on 2026-12-05, commit `9915e96`.

| Mode | hit@1 | hit@4 | recall@4 | recall@8 | mrr | ndcg@4 | latency_p50_ms | latency_p95_ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.500 | 1.000 | 1.000 | 1.000 | 0.667 | 0.611 | 1.090 | 1.210 |
| vector | 0.000 | 0.500 | 0.375 | 0.750 | 0.258 | 0.187 | 14.4 | 15.9 |
| hybrid | 0.250 | 0.750 | 0.750 | 1.000 | 0.508 | 0.447 | 15.9 | 16.7 |
| vector+rerank | 0.250 | 0.750 | 0.750 | 0.750 | 0.438 | 0.371 | 174.6 | 221.0 |
| hybrid+rerank | 0.500 | 1.000 | 1.000 | 1.000 | 0.625 | 0.570 | 180.9 | 208.1 |

## By question type (hybrid+rerank if available, else hybrid)

| Type | Questions | hit@4 | recall@4 | MRR |
| --- | ---: | ---: | ---: | ---: |
| fact | 1 | 1.000 | 1.000 | 0.250 |
| paraphrase | 1 | 1.000 | 1.000 | 0.250 |
| keyword | 1 | 1.000 | 1.000 | 1.000 |
| multi_hop | 1 | 1.000 | 1.000 | 1.000 |

Questions with no relevant passage in the top 4 (hybrid+rerank): none.
