# Real-document benchmark

A harder benchmark on 10 real, freely licensed PDFs (461 pages, 1,542 chunks), against
40 chunks in the fictional set. The PDFs aren't committed; they are downloaded on first use and pinned
by SHA-256.

```sh
python -m evals.real.download                 # optional: run_eval downloads them too
python -m evals.run_eval --dataset real       # retrieval
python -m evals.run_eval --dataset real --generation --pace 25
```

## Documents

| File | Document | License |
| --- | --- | --- |
| `self_rag.pdf` | Asai et al., *Self-RAG* (arXiv 2310.11511v1) | CC BY 4.0 |
| `ragas.pdf` | Es et al., *Ragas* (arXiv 2309.15217v2) | CC BY 4.0 |
| `raptor.pdf` | Sarthi et al., *RAPTOR* (arXiv 2401.18059v1) | CC BY 4.0 |
| `beir.pdf` | Thakur et al., *BEIR* (arXiv 2104.08663v4) | CC BY-SA 4.0 |
| `sentence_bert.pdf` | Reimers & Gurevych, *Sentence-BERT* (arXiv 1908.10084v1) | CC BY-SA 4.0 |
| `nist_ai_rmf.pdf` | NIST AI 100-1, AI Risk Management Framework 1.0 | U.S. government work |
| `nist_genai_profile.pdf` | NIST AI 600-1, Generative AI Profile | U.S. government work |
| `nist_sp_800_63b.pdf` | NIST SP 800-63B, Digital Identity Guidelines: Authentication | U.S. government work |
| `nist_sp_1270.pdf` | NIST SP 1270, Identifying and Managing Bias in AI | U.S. government work |
| `faa_remote_pilot_study_guide.pdf` | FAA-G-8082-22, Remote Pilot sUAS Study Guide | U.S. government work |

U.S. government works are not subject to copyright in the United States (17 U.S.C. 105).
The papers overlap (several cover retrieval and RAG evaluation), and so do the four NIST
documents, so they act as distractors for each other.

## Writing questions

[`questions.jsonl`](questions.jsonl) uses the same format as
[`../dataset.jsonl`](../dataset.jsonl); it starts with 5 examples, one per type.

- `evidence`: short phrases copied exactly from the PDF text. Matching ignores case
  and whitespace. A passage that contains any phrase counts as relevant. For
  `multi_hop`, give one phrase per fact.
- Copy phrases from the extracted text, not from a PDF viewer: line-break hyphens,
  ligatures and page breaks can differ. `run_eval` stops with a list of any phrase it
  can't find in the chunked corpus.
- `unanswerable`: `answerable: false`, `reference_answer: null`, `evidence: []`. Ask
  something plausible that the documents don't cover.

If a source changes upstream, the download fails with a hash mismatch instead of
silently changing the benchmark.
