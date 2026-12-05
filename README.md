# RagBase: chat with your PDFs, with answers you can check

[![CI](https://github.com/srinidhireddychittedi-bit/ragbase/actions/workflows/ci.yml/badge.svg)](https://github.com/srinidhireddychittedi-bit/ragbase/actions/workflows/ci.yml)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Upload PDFs, ask questions, and get answers that cite the exact passage they come from,
or a plain "that's not in your documents" when the answer isn't there. RagBase runs fully
locally with Ollama, or with the Groq API for faster hosted inference. It comes with a
Streamlit chat UI, a REST API, retrieval and answer-quality benchmarks on fictional and
real documents, and a Docker setup.

![RagBase answering a question with a citation and its verified quote](docs/images/demo.png)

<sub>The UI answering from two fictional benchmark documents. The answer cites passage [1]
(marked ✅ among the 4 retrieved sources), shown with the quote the model gave for it,
which was found word for word in the passage.</sub>

**Live demo:** _not deployed yet. The steps are in [docs/deploy.md](docs/deploy.md);
add the URL here afterwards._

## What it does

- **Hybrid retrieval:** BM25 keyword search plus vector search, fused with Reciprocal Rank
  Fusion and reranked by a cross-encoder. Follow-up questions are rewritten into
  standalone search queries.
- **Answers you can check:** the LLM returns structured output with citations and quotes.
  Citations to passages that weren't retrieved are dropped, quotes are checked against
  the source, and the model refuses when the answer isn't in the documents.
- **Agent mode:** an optional tool-calling loop (search, read a page, list or summarize
  documents) with a capped budget, with every tool call shown.
- **Product pieces:** a FastAPI REST API next to the UI on one service layer, chat history
  and thumbs up/down feedback in SQLite or Postgres, usage stats, JSON logs with request
  IDs, and a non-root Docker image.
- **Measured:** 158 offline tests, and benchmarks with a CI quality gate.

More: [architecture](docs/architecture.md) · [configuration](docs/configuration.md) ·
[REST API and database](docs/api.md) · [deployment](docs/deploy.md) ·
[evaluation](evals/README.md)

## Quick start

Requires Python 3.11+.

```sh
git clone https://github.com/srinidhireddychittedi-bit/ragbase.git
cd ragbase
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

**With Groq** (hosted, fastest to try): copy `.env.example` to `.env` and set
`GROQ_API_KEY` (a free key from [console.groq.com](https://console.groq.com/keys)). Your
questions and the retrieved passages are then sent to Groq.

**Fully local with [Ollama](https://ollama.com/)**: leave `GROQ_API_KEY` unset and run
`ollama pull llama3.1:8b`.

```sh
streamlit run app.py          # http://localhost:8501
```

The embedding and reranking models (about 100 MB) are downloaded on first use.

**Docker:** `docker compose up --build` starts the UI on :8501, the API on :8000 and a
Qdrant server (add `--profile ollama` for a local Ollama container).

**REST API:** set `RAGBASE_API_KEY` and run `uvicorn ragbase.api:app --port 8000`; see
[docs/api.md](docs/api.md).

## Results

Two benchmarks ([details](evals/README.md)); retrieval for both was measured at commit
`9915e96`:

- **Fictional:** 10 generated documents (40 chunks), 6 of them distractors with
  near-miss facts, so no model can answer from memory: 38 questions, 30 answerable.
- **Real:** 10 public, freely licensed PDFs (papers, NIST standards and an FAA study
  guide, 1,542 chunks). It starts with 5 example questions (4 answerable), so
  treat its numbers as a smoke test until more questions are added.

**Retrieval:** a passage is relevant if it contains the question's evidence phrase. The
app sends the top 4 passages to the LLM.

| Retrieval mode | Fictional recall@4 | Fictional MRR | Real recall@4 | Real MRR | p50 latency (real) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 0.967 | 0.792 | 1.000 | 0.667 | 1 ms |
| Vector only | 0.967 | 0.799 | 0.375 | 0.258 | 14 ms |
| Hybrid (RRF) | 0.967 | 0.840 | 0.750 | 0.508 | 16 ms |
| Vector + rerank | 1.000 | 0.878 | 0.750 | 0.438 | 175 ms |
| **Hybrid + rerank (default)** | 1.000 | 0.861 | 1.000 | 0.625 | 181 ms |

**Answers:** `openai/gpt-oss-120b` answers and `qwen/qwen3.8-27b`, a different model from
another vendor, judges correctness and faithfulness (real set: commit `9915e96`).

| Metric | Fictional | Real |
| --- | ---: | ---: |
| Correct answers (judge, answerable questions) | pending | 4 / 4 |
| Faithful to the retrieved passages (judge) | pending | 4 / 4 |
| Cites a passage containing the evidence | pending | 3 / 4 |
| All quotes found word for word in the cited passage | pending | 1 / 4 |
| Correct refusals (unanswerable questions) | pending | 1 / 1 |
| False refusals (answerable questions) | pending | 0 / 4 |
| Latency p50 / p95, end to end | pending | 1.59 s / 1.79 s |
| Judge calls that failed after retries | pending | 0 |

The fictional-set answer run is pending: it stopped on Groq's free-tier limit of
200,000 tokens per day. To run it: `python -m evals.run_eval --generation --pace 25`.

Full results: [fictional](evals/results/fictional/) · [real](evals/results/real/). CI fails
if the default pipeline's recall@4 on the fictional set drops below 0.9.

## Design decisions

- **Hybrid + rerank is the default retrieval mode.** On the real documents it ties BM25
  alone on recall@4 (1.000) and has the best MRR of the modes the app supports
  (0.625; vector search alone gets 0.375 recall@4). It is the only mode
  with every evidence phrase in the top 4 on both datasets.
- **Hybrid retrieval instead of vectors alone.** Embeddings handle paraphrases but miss
  exact tokens like error codes and part numbers; BM25 is the opposite. RRF merges the two
  rankings using ranks only, so it needs no score calibration.
- **Rerank a wide list, send a short one.** Each search returns 8 passages and the
  cross-encoder picks 4. Reranking adds about 165 ms per question on a CPU (real
  set), small next to an LLM call, and keeps the prompt to about 1,300 input
  tokens.
- **Structured output plus validation, not trust.** The model returns citations with
  quotes; the code drops citations to passages it never saw and checks each quote against
  the source, and the UI warns about any quote it can't find. Refusal is an explicit
  `answerable` field, not a phrase to search for in the text.
- **A judge from a different model family.** An LLM grading its own answers can be
  lenient with itself, so the evals use a separate judge model and record both names.
- **Results tied to a commit.** The eval runner refuses to run with uncommitted changes
  and records `git rev-parse --short HEAD`, so every number points at code you can check
  out.
- **Index keyed by content hash.** Files are identified by SHA-256, not name, so
  re-uploading or renaming a file never re-embeds it.
- **One service layer for UI and API.** `RagService` owns the use cases, and Streamlit and
  FastAPI are thin adapters, so a question is stored, logged and rated the same way in
  both.
- **Tests never touch a real model.** A hash-based fake embedder and a scripted fake LLM
  keep the test suite offline and fast, and give the eval pipeline a dry run in CI.

## What I learned

<!-- TODO: write this section yourself. -->

## Credits

Based on [RagBase](https://github.com/curiousily/ragbase) by Venelin Valkov (MIT License).
This version rebuilds it with hybrid retrieval, validated structured answers, an agent
mode, a REST API with storage and feedback, evaluation benchmarks, and a Docker setup.
Licensed under the [MIT License](LICENSE).
