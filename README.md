# RagBase - Private Chat with Your Documents

> Completely local RAG with a chat UI. Upload PDFs, ask questions, get answers with cited sources.

RagBase extracts the text from your PDFs, indexes it in a local Qdrant vector database, and
answers questions with a local LLM (Ollama) or, optionally, the Groq API. Nothing leaves your
machine unless you choose Groq.

**Live demo:** _not deployed yet. Add the URL here after deploying (see [docs/deploy.md](docs/deploy.md))._

## Features

- Chat with one or more PDFs at once, with conversation memory
- Hybrid retrieval: BM25 keyword search + vector search, fused with Reciprocal Rank Fusion,
  then reranked with FlashRank
- Follow-up questions ("what about page 3?") are rewritten into standalone search queries
- Structured answers: the LLM returns a validated `Answer` (text, citations with quotes,
  confidence, `answerable`). Citations to passages that weren't retrieved are dropped, quotes
  are checked against the source, and malformed replies are retried once
- Says "not in your documents" (`answerable=false`) instead of guessing
- Optional agent mode: a small tool-calling loop (search, read a page, list or summarize
  documents; max 5 calls) with every tool call shown in the UI
- REST API (FastAPI) next to the chat UI, both on one shared service layer: upload documents,
  ask questions, read conversations, send feedback, view usage stats
- Conversations, messages, thumbs up/down feedback and a query log are stored in SQLite
  (or Postgres, by changing one URL) through SQLAlchemy 2.0
- Runs fully locally: Ollama for the LLM, FastEmbed for embeddings, FlashRank for reranking
- Optional Groq API for fast hosted inference (used automatically when `GROQ_API_KEY` is set)
- Persistent index keyed by file content hash: restarts and re-uploads never re-embed
  unchanged documents
- Every setting is configurable through environment variables or a `.env` file
- Tested: the test suite runs without downloading any model or calling an LLM

## Quick start

Requires Python 3.10+ and [Ollama](https://ollama.com/).

```sh
git clone https://github.com/srinidhireddychittedi-bit/ragbase.git
cd ragbase
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Fetch the LLM (`llama3.1:8b` by default; it supports the tool calling that agent mode needs) and start Ollama:

```sh
ollama pull llama3.1:8b
ollama serve
```

Start RagBase:

```sh
streamlit run app.py
```

Open http://localhost:8501, upload your PDFs in the sidebar and start asking questions.

### REST API (optional)

Set an API key (write endpoints stay disabled without one) and start the server:

```sh
export RAGBASE_API_KEY=change-me
uvicorn ragbase.api:app --port 8000
```

Interactive docs are at http://localhost:8000/docs. See the [API reference](#rest-api) below.

The on-disk vector index can only be opened by one process at a time. To run the UI and
the API together, start a Qdrant server (`docker run -p 6333:6333 qdrant/qdrant`) and set
`RAGBASE_QDRANT_URL=http://localhost:6333` for both.

### Run with Docker

```sh
cp .env.example .env              # add GROQ_API_KEY (and RAGBASE_API_KEY for the API)
docker compose up --build         # UI on :8501, API on :8000, plus a Qdrant server
docker compose --profile ollama up --build   # fully local, with an Ollama container
```

The image is multi-stage, runs as a non-root user, has a health check and logs JSON.
Deploying to Streamlit Community Cloud, Render or Fly.io: [docs/deploy.md](docs/deploy.md).

### Use Groq instead of Ollama (optional)

Copy `.env.example` to `.env` and add your key:

```sh
GROQ_API_KEY=YOUR_API_KEY
```

When the key is set, RagBase uses Groq (`openai/gpt-oss-120b` by default). Set
`RAGBASE_LLM_PROVIDER=ollama` to keep using Ollama anyway.

## Architecture

```
PDFs ──► Ingestor ──► Qdrant (on disk, chunks tagged with file SHA-256)
          │  skip files whose hash is already indexed
          │  pypdfium2 text per page
          │  recursive character splitter
          │  FastEmbed embeddings
          ▼
Question ──► Query rewriter ──► Retriever ──────────────► Answer generator ──► validated Answer
              │ follow-up →      │ vector search (top k)    │ structured output   │ citations checked
              │ standalone query │ BM25 search (top k)      │ (tool calling /     │ against sources,
                                 │ Reciprocal Rank Fusion   │ JSON mode),         │ quotes verified,
                                 │ FlashRank rerank (top n) │ retry once          │ answerable flag
                                 │ optional LLM filter

Agent mode: the LLM calls search_documents / get_page / list_documents /
summarize_document (max 5 calls); the passages it saw go to the same answer generator.
```

| Module | Purpose |
| --- | --- |
| `src/ragbase/config.py` | All settings, loaded from env vars / `.env` |
| `src/ragbase/uploader.py` | Stores uploads under content-hashed, sanitized names |
| `src/ragbase/ingestor.py` | PDF text extraction (with page numbers) and chunking |
| `src/ragbase/embeddings.py` | FastEmbed wrapper |
| `src/ragbase/vector_store.py` | Qdrant collection keyed by file hash: add, search, scope to files |
| `src/ragbase/bm25.py` | BM25 keyword index in plain Python |
| `src/ragbase/retriever.py` | Vector / hybrid (RRF) search → rerank → optional LLM filter |
| `src/ragbase/query_rewriter.py` | Turns follow-up questions into standalone search queries |
| `src/ragbase/errors.py` | Maps LLM/network failures to actionable messages |
| `src/ragbase/model.py` | Creates the Ollama or Groq chat model |
| `src/ragbase/schemas.py` | The `Answer` / `Citation` models the LLM must return |
| `src/ragbase/chain.py` | Prompt, structured output with retry, answer validation |
| `src/ragbase/agent.py` | Agent mode: tools and a hand-written tool-calling loop |
| `src/ragbase/presentation.py` | Turns a result into a JSON-serialisable chat message |
| `src/ragbase/pipeline.py` | Wires everything together |
| `src/ragbase/db.py` | SQLAlchemy tables and engine setup |
| `src/ragbase/repository.py` | All SQL: documents, conversations, feedback, query log, stats |
| `src/ragbase/service.py` | `RagService`: the use cases shared by the UI and the API |
| `src/ragbase/api.py` | FastAPI app |
| `app.py` | Streamlit UI |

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

## REST API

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

```sh
curl -H "X-API-Key: $RAGBASE_API_KEY" -F files=@manual.pdf localhost:8000/documents
curl -H "X-API-Key: $RAGBASE_API_KEY" -H "Content-Type: application/json" \
     -d '{"question": "What is the warranty period?"}' localhost:8000/ask
```

Errors: `401` bad or missing key, `404` unknown conversation / document / message,
`409` no documents uploaded yet, `422` invalid input or unusable PDF, `502` the LLM failed
(the message says how to fix it), `503` no API key configured.

Conversation IDs are random UUIDs, since reading a conversation needs no key.

## Database schema

```
documents ─┬─< chunks ─────────────< query_log_chunks >── query_log
           │   (id = Qdrant point id)   (rank)              │ question, latency_ms, model
           │                                                │
conversations ─< messages ─┬─ answer_feedback (one per message, rating ±1)
                (payload:  └───────────────────────────────<┘ query_log.message_id
                 structured answer)
```

| Table | Key columns |
| --- | --- |
| `documents` | `file_hash` (unique), `filename`, `pages`, `storage_path`, `uploaded_at` |
| `chunks` | `id` (same UUID as the Qdrant point), `document_id` → documents, `page`, `chunk_index`, `text_hash` |
| `conversations` | `id` (UUID), `created_at` |
| `messages` | `conversation_id` → conversations, `role` (user/assistant), `content`, `payload` (JSON), `created_at` |
| `answer_feedback` | `message_id` → messages (unique), `rating` (−1 or 1), `comment` |
| `query_log` | `question`, `latency_ms`, `model`, `message_id` → messages, `created_at` |
| `query_log_chunks` | `query_id` → query_log, `chunk_id` → chunks, `rank` |

Foreign keys cascade on delete, and the columns used for lookups are indexed. The chunks a
query retrieved are stored in a link table rather than a JSON list, so "most-asked
documents" is a plain join that works the same on SQLite and Postgres. Tables are created
on startup; a deployment that changes the schema over time should add Alembic migrations.

## Evaluation

Retrieval on the bundled benchmark ([`evals/`](evals/README.md)): 30 answerable questions
over 10 fictional documents (40 chunks), 6 of which are distractors with near-miss facts.
A passage is relevant if it contains the question's evidence phrase. The app sends the
top 4 passages to the LLM.

| Retrieval mode | hit@1 | hit@4 | recall@4 | MRR | NDCG@4 | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 0.700 | 0.967 | 0.967 | 0.792 | 0.835 | <0.1 ms |
| Vector only | 0.667 | 0.967 | 0.967 | 0.799 | 0.839 | 4 ms |
| Hybrid (RRF) | 0.733 | 0.967 | 0.967 | 0.840 | 0.869 | 4 ms |
| **Hybrid + rerank (default)** | 0.767 | **1.000** | **1.000** | 0.861 | 0.898 | 96 ms |

Hybrid search puts the right passage first more often than either method alone, and
reranking moves every question's evidence into the top 4. Vector + rerank scored about
the same (MRR 0.878): with 30 questions, one question is worth 3.3 points. Full results:
[`evals/results/retrieval.md`](evals/results/retrieval.md). CI fails if the default
pipeline's recall@4 drops below 0.9.

Answers on the same benchmark, all 38 questions, with the default Groq model
`openai/gpt-oss-120b` and the default pipeline (hybrid + rerank, top 4 passages):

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

These are scores on a small, synthetic benchmark, not a general accuracy claim. The
judge is the same model that answers, so all 38 answers were also checked by hand. Every
verdict holds, with one nitpick: one answer added a "$" that the documents never state. Full results: [`evals/results/generation.md`](evals/results/generation.md).

## Development

```sh
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy                          # type-checks src/
python -m evals.run_eval      # retrieval benchmark (downloads the local models once)
```

CI runs the same checks on Python 3.11–3.13 for every push and pull request, plus the
retrieval benchmark with a quality threshold, and builds the Docker image and
smoke-tests both containers (non-root user, health checks, request IDs in the logs).

## Tech stack

- [Ollama](https://ollama.com/) - run local LLMs
- [Groq API](https://groq.com/) - fast hosted inference
- [LangChain](https://www.langchain.com/) - prompts and chat model integrations
- [Qdrant](https://qdrant.tech/) - vector search
- [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) - fast reranking
- [FastEmbed](https://qdrant.github.io/fastembed/) - lightweight local embeddings
- [Streamlit](https://streamlit.io/) - chat UI
- [FastAPI](https://fastapi.tiangolo.com/) - REST API
- [SQLAlchemy](https://www.sqlalchemy.org/) - SQLite / Postgres storage
- [PDFium](https://pdfium.googlesource.com/pdfium/) via pypdfium2 - PDF text extraction

## Credits

Based on [RagBase](https://github.com/curiousily/ragbase) by Venelin Valkov (MIT License).
