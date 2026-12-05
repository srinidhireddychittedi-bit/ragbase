# Architecture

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
- 158 tests that never download a model or call an LLM (fakes and mocks only)
- Retrieval and answer-quality benchmarks (`evals/`): 38 questions over 10 fictional
  documents, and a harder set on 10 real public PDFs (1,542 chunks). CI fails if retrieval recall drops
- CI on Python 3.11–3.13: ruff, mypy, pytest, the retrieval benchmark, and a Docker
  build with smoke tests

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
tests/                     158 tests, offline, with fake embedder and fake LLM
docs/deploy.md             Docker, Streamlit Cloud, Render, Fly.io, operations
```

## Limitations

- **No OCR.** Scanned PDFs have no text layer; they are skipped with a message saying so
  rather than indexed.
- **English-centric models.** `bge-small-en-v1.5` and the MS MARCO reranker are English
  models; other languages will retrieve worse. Both are configurable.
- **Small benchmarks.** The fictional set has 38 questions (one question moves a metric
  by 3.3 points), and the real-document set starts with 5 example questions. Both show
  the pipeline works and catch regressions; neither is a general accuracy claim. The
  LLM judge is a different model from the answerer, but still an LLM.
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

## Development

```sh
pip install -e ".[dev]"
pytest                          # 158 tests, about 4 s, no network
ruff check . && ruff format --check .
mypy                            # type-checks src/
python -m evals.run_eval        # retrieval benchmark (downloads the local models once)
```

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs lint, types and tests on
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
