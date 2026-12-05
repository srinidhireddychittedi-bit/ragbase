# RagBase: chat with your PDFs, with answers you can check

[![CI](https://github.com/srinidhireddychittedi-bit/ragbase/actions/workflows/ci.yml/badge.svg)](https://github.com/srinidhireddychittedi-bit/ragbase/actions/workflows/ci.yml)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Upload PDFs, ask questions, and get answers that cite the exact passage they come from,
or a plain "that's not in your documents" when the answer isn't there. RagBase runs fully
locally with Ollama, or with the Groq API for faster hosted inference. It comes with a
Streamlit chat UI, a REST API, a measured retrieval and answer-quality benchmark, and a
Docker setup.

**Measured on the bundled benchmark** ([details](#evaluation)): the default hybrid +
rerank pipeline finds the evidence in the top 4 passages for 30 of 30 questions
(BM25 or vector search alone: 29 of 30). With `openai/gpt-oss-120b` on Groq, answers were
judged correct on 30 of 30 answerable questions, the model correctly refused all 8
unanswerable ones, and the median end-to-end latency was 1.19 s.

![RagBase answering a question with a citation and its verified quote](docs/images/demo.png)

<sub>The UI answering from two fictional benchmark documents. The answer cites passage [1]
(marked ✅ among the 4 retrieved sources), shown with the quote the model gave for it,
which was found word for word in the passage.</sub>

**Live demo:** _not deployed yet. Add the URL here after deploying (see [docs/deploy.md](docs/deploy.md))._

## Contents

- [Features](#features)
- [Quick start](#quick-start): [local with Ollama](#local-with-ollama) ·
  [Groq](#with-groq) · [Docker](#with-docker) · [REST API](#rest-api)
- [Architecture](#architecture)
- [Evaluation](#evaluation)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Configuration](#configuration) · [API reference](#api-reference) ·
  [Database schema](#database-schema)
- [Project structure](#project-structure) · [Development](#development) · [Credits](#credits)

## Features

**Retrieval**
- Hybrid search: BM25 keyword search plus vector search, fused with Reciprocal Rank
  Fusion, then reranked with a FlashRank cross-encoder
- Follow-up questions ("what about the warranty?") are rewritten into standalone search
  queries using the conversation
- Persistent Qdrant index keyed by each file's SHA-256: restarts and re-uploads never
  re-embed an unchanged document

**Answers**
- Structured output: the LLM must return a validated `Answer` (text, citations with
  quotes, confidence, `answerable`)
- Citations to passages that weren't retrieved are dropped, and each quote is checked
  word for word against its source. A malformed reply is retried once
- Says "not in your documents" (`answerable=false`) instead of guessing
- Optional agent mode: a small tool-calling loop (search, read a page, list or summarize
  documents; at most 5 calls by default), with every tool call shown in the UI

**Product and operations**
- Streamlit chat UI and a FastAPI REST API, both on one shared service layer
- Conversations, thumbs up/down feedback and a query log stored in SQLite, or Postgres by
  changing one URL (SQLAlchemy 2.0)
- Usage stats: questions per day, average latency, thumbs-up rate, most-asked documents
- JSON logs with a request ID per request, retries with backoff on LLM rate limits,
  upload limits, friendly error messages for every failure the user can fix
- Multi-stage, non-root Docker image with a health check, and a Compose file with a Qdrant
  server and an optional Ollama container

**Quality**
- 145 tests that never download a model or call an LLM (fakes and mocks only)
- Retrieval and answer-quality benchmark (`evals/`): 38 questions over 10 fictional
  documents. CI fails if retrieval recall drops
- CI on Python 3.11–3.13: ruff, mypy, pytest, the retrieval benchmark, and a Docker
  build with smoke tests

## Quick start

### Local with Ollama

Requires Python 3.11+ and [Ollama](https://ollama.com/). Nothing leaves your machine.

```sh
git clone https://github.com/srinidhireddychittedi-bit/ragbase.git
cd ragbase
python -m venv .venv && source .venv/bin/activate
pip install -e .

ollama pull llama3.1:8b      # the default model; it supports the tool calling agent mode needs
ollama serve                 # in another terminal, if Ollama isn't already running

streamlit run app.py
```

Open http://localhost:8501, upload PDFs in the sidebar and ask questions. The embedding
and reranking models (about 100 MB) are downloaded on first use into `.ragbase/models`.

### With Groq

Copy `.env.example` to `.env` and add a key from [console.groq.com](https://console.groq.com/keys):

```sh
GROQ_API_KEY=YOUR_API_KEY
```

When the key is set, RagBase uses Groq (`openai/gpt-oss-120b` by default) and Ollama isn't
needed. Set `RAGBASE_LLM_PROVIDER=ollama` to keep using Ollama anyway. Your questions and
the retrieved passages are then sent to Groq.

### With Docker

```sh
cp .env.example .env                          # add GROQ_API_KEY, and RAGBASE_API_KEY for the API
docker compose up --build                     # UI on :8501, API on :8000, plus a Qdrant server
docker compose --profile ollama up --build    # fully local, with an Ollama container
```

With the Ollama profile, pull the model once:
`docker compose exec ollama ollama pull llama3.1:8b`. Deploying to Streamlit Community
Cloud, Render or Fly.io is covered in [docs/deploy.md](docs/deploy.md).

### REST API

Set an API key (write endpoints stay disabled without one) and start the server:

```sh
export RAGBASE_API_KEY=change-me
uvicorn ragbase.api:app --port 8000
```

```sh
curl -H "X-API-Key: $RAGBASE_API_KEY" -F files=@manual.pdf localhost:8000/documents
curl -H "X-API-Key: $RAGBASE_API_KEY" -H "Content-Type: application/json" \
     -d '{"question": "What is the warranty period?"}' localhost:8000/ask
```

Interactive docs are at http://localhost:8000/docs; the endpoints are listed in the
[API reference](#api-reference). The on-disk index can only be opened by one process at a
time, so to run the UI and the API together, start a Qdrant server
(`docker run -p 6333:6333 qdrant/qdrant`) and set `RAGBASE_QDRANT_URL=http://localhost:6333`
for both (Docker Compose does this for you).

## Architecture

```mermaid
flowchart TB
    subgraph clients[Clients]
        UI[Streamlit UI<br/>app.py]
        API[FastAPI<br/>api.py]
    end
    UI --> SVC
    API --> SVC
    SVC[RagService<br/>service.py] --> DB[(SQLite / Postgres<br/>conversations, feedback,<br/>query log)]

    subgraph ingest[Indexing]
        PDF[PDF upload] --> UP[Uploader<br/>size, type, SHA-256]
        UP --> ING[Ingestor<br/>pypdfium2 text per page,<br/>1024-char chunks]
        ING --> EMB[FastEmbed<br/>bge-small-en-v1.5]
    end
    SVC --> UP
    EMB --> QD[(Qdrant<br/>chunks keyed by file hash)]

    subgraph answer[Answering]
        Q[Question] --> RW[Query rewriter<br/>follow-up → standalone]
        RW --> VS[Vector search top 8]
        RW --> BM[BM25 top 8]
        VS --> RRF[Reciprocal Rank Fusion]
        BM --> RRF
        RRF --> RR[FlashRank rerank<br/>top 4]
        RR --> GEN[LLM structured output<br/>Ollama or Groq]
        GEN --> VAL[Validate: drop unknown citations,<br/>verify quotes, retry once]
    end
    SVC --> Q
    QD --> VS
    QD --> BM
    VAL --> SVC
```

In agent mode the LLM instead calls `search_documents`, `get_page`, `list_documents` and
`summarize_document` (5 calls at most by default), and the passages it read go to the same
answer generator and validation.

The UI and the API never touch the database or the pipeline directly: both call
`RagService`, so a question asked in either one is stored, logged and rated the same way.

## Evaluation

The benchmark in [`evals/`](evals/README.md) has 10 fictional documents (generated, so no
model has seen them in training): 4 hold the answers, and 6 are distractors with
near-miss facts, such as a quick-start guide that repeats some of the manual's numbers. The
38 questions cover facts, paraphrases, exact keywords and codes, multi-hop questions, and
8 questions the documents can't answer. A retrieved passage counts as relevant if it
contains the question's evidence phrase, so the labels don't depend on chunk IDs.

### Retrieval

30 answerable questions over 40 chunks. The app sends the top 4 passages to the LLM.

| Retrieval mode | hit@1 | hit@4 | recall@4 | MRR | NDCG@4 | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 0.700 | 0.967 | 0.967 | 0.792 | 0.835 | <0.1 ms |
| Vector only | 0.667 | 0.967 | 0.967 | 0.799 | 0.839 | 4 ms |
| Hybrid (RRF) | 0.733 | 0.967 | 0.967 | 0.840 | 0.869 | 4 ms |
| **Hybrid + rerank (default)** | 0.767 | **1.000** | **1.000** | 0.861 | 0.898 | 96 ms |

Hybrid search puts the right passage first more often than either method alone, and
reranking moves every question's evidence into the top 4. Vector + rerank scored about
the same (MRR 0.878): with 30 questions, one question is worth 3.3 points, so the two are
not meaningfully different here. Full results:
[`evals/results/fictional/retrieval.md`](evals/results/fictional/retrieval.md). CI runs this benchmark and
fails if the default pipeline's recall@4 drops below 0.9.

### Answers

All 38 questions, with `openai/gpt-oss-120b` on Groq and the default pipeline:

| Metric | Result |
| --- | ---: |
| Answer correctness (LLM judge, 30 answerable questions) | 30 / 30 |
| Faithfulness to the retrieved passages (LLM judge) | 30 / 30 |
| Cites a passage that contains the evidence | 30 / 30 |
| Citation quotes found word for word in the cited passage | 29 / 30 |
| Correct refusals on unanswerable questions | 8 / 8 |
| False refusals on answerable questions | 0 / 30 |
| Latency per answer, p50 / p95 (end to end, incl. retrieval) | 1.19 s / 1.71 s |
| Tokens per question, input / output | 958 / 215 |

The judge is the same model that answers, so all 38 answers were also checked by hand.
Every verdict holds, with one nitpick: one answer added a "$" that the documents never
state. Requests that hit Groq's free-tier rate limit are counted and left out of the
latency numbers (none did in this run). Full results:
[`evals/results/real/generation.md`](evals/results/real/generation.md) (real dataset; the fictional answer run is pending a re-run).

```sh
python -m evals.run_eval                                  # retrieval (local models only)
python -m evals.run_eval --generation --pace 25           # answers too (needs an LLM; pace for Groq's free tier)
```

## Design decisions

- **Hybrid retrieval instead of vectors alone.** Embeddings handle paraphrases but miss
  exact tokens like error codes and part numbers; BM25 is the opposite. RRF merges the two
  rankings using ranks only, so it needs no score calibration. On the benchmark it raised
  MRR from 0.80 to 0.84, and reranking took recall@4 from 0.967 to 1.0.
- **Rerank a wide list, send a short one.** Each search returns 8 passages, the
  cross-encoder picks 4. That costs about 90 ms per question on a CPU, which is small next
  to an LLM call, and keeps the prompt to about 1,000 tokens.
- **Structured output plus validation, not trust.** The model returns citations with
  quotes; the code drops citations to passages it never saw and checks each quote against
  the source; the UI warns about any quote it can't find. Refusal is an explicit
  `answerable` field, not a phrase to search for in the text.
- **Index keyed by content hash.** Files are identified by SHA-256, not name, so
  re-uploading or renaming a file never re-embeds it, and two files with the same name
  can't collide.
- **One service layer for UI and API.** `RagService` owns the use cases; Streamlit and
  FastAPI are thin adapters. This is what made adding the API and the feedback loop cheap.
- **Retrieved chunks stored in a link table.** `query_log_chunks` instead of a JSON list,
  so "most-asked documents" is a plain join that works the same on SQLite and Postgres.
- **Evaluation labels by evidence phrase.** Relevance is "the passage contains this
  phrase", checked by a test against the chunked corpus, so changing the chunk size doesn't
  silently break the labels.
- **Tests never touch a real model.** A hash-based fake embedder and a scripted fake LLM
  make the 145 tests run in about 4 seconds offline, and the same fakes give the eval
  pipeline a dry run in CI.

## Limitations

- **No OCR.** Scanned PDFs have no text layer; they are skipped with a message saying so
  rather than indexed.
- **English-centric models.** `bge-small-en-v1.5` and the MS MARCO reranker are English
  models; other languages will retrieve worse. Both are configurable.
- **Small, synthetic benchmark.** 38 questions over 10 short documents show the pipeline
  works and catch regressions; they are not a general accuracy claim. One question is
  3.3 points, and the LLM judge is the same model that answers.
- **Single user, no access control on reads.** There are no user accounts: the API key
  protects writes and admin stats, and conversation IDs are random UUIDs, but anyone who
  can reach the API can list documents.
- **One process per on-disk index.** Running the UI and the API together needs a Qdrant
  server (Docker Compose sets one up).
- **BM25 lives in memory.** It is rebuilt from the stored chunks for each document
  selection: fine for one person's PDFs, not for millions of chunks.
- **No streaming.** Answers appear when complete, because they are validated as a whole
  before they are shown.
- **No migrations.** Tables are created on startup; a long-lived deployment should add
  Alembic.
- **Image size.** The Docker image is about 1.2 GB, mostly ONNX Runtime and the Python
  ML stack, and the app needs about 450 MB of RAM once a document is indexed.

## Configuration

Set any of these in the environment or in `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Description |
| --- | --- | --- |
| `RAGBASE_LLM_PROVIDER` | auto | `ollama` or `groq`; auto picks Groq when `GROQ_API_KEY` is set |
| `RAGBASE_OLLAMA_MODEL` | `llama3.1:8b` | Ollama model name |
| `RAGBASE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `GROQ_API_KEY` | | Groq API key |
| `RAGBASE_GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model name ([available models](https://console.groq.com/docs/models)) |
| `RAGBASE_TEMPERATURE` | `0.0` | Sampling temperature |
| `RAGBASE_REQUEST_TIMEOUT` | `120` | Seconds before an LLM call times out |
| `RAGBASE_LLM_MAX_RETRIES` | `2` | Retries with backoff: Groq rate limits / server errors, Ollama connection failures |
| `RAGBASE_MAX_UPLOAD_MB` / `RAGBASE_MAX_PAGES` | `50` / `500` | Per-file upload limits |
| `RAGBASE_MAX_UPLOAD_FILES` | `20` | Files per upload |
| `RAGBASE_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any FastEmbed text model |
| `RAGBASE_CHUNK_SIZE` / `RAGBASE_CHUNK_OVERLAP` | `1024` / `128` | Chunking, in characters |
| `RAGBASE_RETRIEVAL_MODE` | `hybrid` | `hybrid` (BM25 + vector, fused with RRF) or `vector` |
| `RAGBASE_RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RAGBASE_RETRIEVER_K` | `8` | Passages fetched by each search method before reranking |
| `RAGBASE_RERANK_ENABLED` | `true` | Rerank passages with FlashRank |
| `RAGBASE_RERANK_TOP_N` | `4` | Passages kept after reranking |
| `RAGBASE_LLM_FILTER_ENABLED` | `false` | Ask the LLM to drop irrelevant passages (slower) |
| `RAGBASE_AGENT_MAX_TOOL_CALLS` | `5` | Tool-call budget per question in agent mode (1-10) |
| `RAGBASE_QUERY_REWRITE_ENABLED` | `true` | Rewrite follow-ups into standalone queries (one extra LLM call per follow-up) |
| `RAGBASE_HISTORY_MESSAGES` | `6` | Previous messages sent with each question |
| `RAGBASE_CONVERSATION_MESSAGES_LIMIT` | `0` | Max messages per conversation (0 = no limit) |
| `RAGBASE_PERSIST_INDEX` | `true` | Keep the vector index on disk across restarts |
| `RAGBASE_DATA_DIR` | `.ragbase` | Where uploads, the index, the database and downloaded models are stored |
| `RAGBASE_QDRANT_URL` | | Use a Qdrant server instead of the on-disk index (needed to run UI and API together) |
| `RAGBASE_DATABASE_URL` | `sqlite:///<data dir>/ragbase.db` | Any SQLAlchemy URL, e.g. `postgresql+psycopg://user:pass@host/db` (install the driver) |
| `RAGBASE_API_KEY` | | Key for the API's write and admin endpoints (`X-API-Key` header); unset = disabled |
| `RAGBASE_LOG_LEVEL` / `RAGBASE_LOG_FORMAT` | `INFO` / `text` | `json` writes one JSON object per line, with a `request_id` (default in Docker) |

## API reference

Endpoints marked 🔑 need the `X-API-Key` header. Full schemas are in `/docs`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Database and vector store status |
| `GET` | `/documents` | List indexed documents |
| `POST` | `/documents` 🔑 | Upload PDFs (multipart `files`); indexes them; `201` |
| `POST` | `/ask` 🔑 | `{"question", "conversation_id"?, "document_ids"?, "agent"?}` → structured `Answer`, sources, latency |
| `GET` | `/conversations/{id}` | All messages of a conversation, with answer details and ratings |
| `POST` | `/feedback` 🔑 | `{"message_id", "rating": "up" \| "down", "comment"?}`; `204` |
| `GET` | `/admin/stats` 🔑 | Questions per day, average latency, thumbs-up rate, most-asked documents |

Errors: `401` bad or missing key, `404` unknown conversation / document / message,
`409` no documents uploaded yet, `413` too many or too large files, `422` invalid input or
unusable PDF, `502` the LLM failed (the message says how to fix it), `503` no API key
configured. Every response carries an `X-Request-ID` header (send your own to trace a
request through the logs).

## Database schema

```mermaid
erDiagram
    documents ||--o{ chunks : "split into"
    conversations ||--o{ messages : contains
    messages ||--o| answer_feedback : "rated by"
    messages ||--o| query_log : "logged as"
    query_log ||--o{ query_log_chunks : retrieved
    chunks ||--o{ query_log_chunks : "retrieved in"

    documents {
        int id PK
        string file_hash UK
        string filename
        int pages
        string storage_path
        datetime uploaded_at
    }
    chunks {
        string id PK "same UUID as the Qdrant point"
        int document_id FK
        int page
        int chunk_index
        string text_hash
    }
    conversations {
        string id PK "random UUID"
        datetime created_at
    }
    messages {
        int id PK
        string conversation_id FK
        string role "user or assistant"
        text content
        json payload "structured answer"
        datetime created_at
    }
    answer_feedback {
        int id PK
        int message_id FK "unique"
        int rating "-1 or 1"
        text comment
    }
    query_log {
        int id PK
        text question
        float latency_ms
        string model
        int message_id FK
        datetime created_at
    }
    query_log_chunks {
        int query_id PK, FK
        string chunk_id PK, FK
        int rank
    }
```

Foreign keys cascade on delete, and the columns used for lookups are indexed. Timestamps
are stored in UTC.

## Project structure

```
app.py                     Streamlit UI
src/ragbase/
  config.py                all settings, from env vars / .env (pydantic-settings)
  uploader.py              validates uploads, stores them under content-hashed names
  ingestor.py              PDF text per page, chunking, indexing of new files only
  embeddings.py            FastEmbed wrapper
  vector_store.py          Qdrant collection keyed by file hash
  bm25.py                  BM25 keyword index in plain Python
  retriever.py             vector / hybrid (RRF) search → rerank → optional LLM filter
  query_rewriter.py        follow-up question → standalone search query
  schemas.py               the Answer / Citation models the LLM must return
  chain.py                 prompt, structured output with retry, answer validation
  agent.py                 agent mode: tools and a hand-written tool-calling loop
  model.py, errors.py      Ollama / Groq chat models; actionable error messages
  pipeline.py              wires the pieces together
  db.py, repository.py     SQLAlchemy tables; all SQL
  service.py               RagService, shared by the UI and the API
  api.py                   FastAPI app
  logs.py                  text / JSON logging with request IDs
  healthcheck.py           container health check for the UI and the API
evals/                     benchmark corpus, dataset, metrics, run_eval CLI, results
tests/                     145 tests, offline, with fake embedder and fake LLM
docs/deploy.md             Docker, Streamlit Cloud, Render, Fly.io, operations
```

## Development

```sh
pip install -e ".[dev]"
pytest                          # 145 tests, about 4 s, no network
ruff check . && ruff format --check .
mypy                            # type-checks src/
python -m evals.run_eval        # retrieval benchmark (downloads the local models once)
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint, types and tests on
Python 3.11–3.13 for every push and pull request, runs the retrieval benchmark with a
quality gate, and builds the Docker image and smoke-tests both containers (non-root user,
health checks, request IDs in the logs).

## Tech stack

[Streamlit](https://streamlit.io/) · [FastAPI](https://fastapi.tiangolo.com/) ·
[LangChain](https://www.langchain.com/) · [Ollama](https://ollama.com/) ·
[Groq](https://groq.com/) · [Qdrant](https://qdrant.tech/) ·
[FastEmbed](https://qdrant.github.io/fastembed/) ·
[FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) ·
[SQLAlchemy](https://www.sqlalchemy.org/) · [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) ·
Docker · GitHub Actions

## Credits

Based on [RagBase](https://github.com/curiousily/ragbase) by Venelin Valkov (MIT License).
This version rebuilds it with hybrid retrieval, validated structured answers, an agent
mode, a REST API with storage and feedback, an evaluation benchmark, and a Docker setup.
Licensed under the [MIT License](LICENSE).
