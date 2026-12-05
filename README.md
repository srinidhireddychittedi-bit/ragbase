# RagBase - Private Chat with Your Documents

> Completely local RAG with a chat UI. Upload PDFs, ask questions, get answers with cited sources.

RagBase extracts the text from your PDFs, indexes it in a local Qdrant vector database, and
answers questions with a local LLM (Ollama) or, optionally, the Groq API. Nothing leaves your
machine unless you choose Groq.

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

### Use Groq instead of Ollama (optional)

Copy `.env.example` to `.env` and add your key:

```sh
GROQ_API_KEY=YOUR_API_KEY
```

When the key is set, RagBase uses Groq (`llama-3.3-70b-versatile` by default). Set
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
| `app.py` | Streamlit UI |

## Configuration

Set any of these in the environment or in `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Description |
| --- | --- | --- |
| `RAGBASE_LLM_PROVIDER` | auto | `ollama` or `groq`; auto picks Groq when `GROQ_API_KEY` is set |
| `RAGBASE_OLLAMA_MODEL` | `llama3.1:8b` | Ollama model name |
| `RAGBASE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `GROQ_API_KEY` | | Groq API key |
| `RAGBASE_GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `RAGBASE_TEMPERATURE` | `0.0` | Sampling temperature |
| `RAGBASE_REQUEST_TIMEOUT` | `120` | Seconds before an LLM call times out |
| `RAGBASE_MAX_UPLOAD_MB` / `RAGBASE_MAX_PAGES` | `50` / `500` | Per-file upload limits |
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
| `RAGBASE_DATA_DIR` | `.ragbase` | Where uploads, the index and downloaded models are stored |

## Development

```sh
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

CI runs the same checks on Python 3.11–3.13 for every push and pull request.

## Tech stack

- [Ollama](https://ollama.com/) - run local LLMs
- [Groq API](https://groq.com/) - fast hosted inference
- [LangChain](https://www.langchain.com/) - prompts and chat model integrations
- [Qdrant](https://qdrant.tech/) - vector search
- [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) - fast reranking
- [FastEmbed](https://qdrant.github.io/fastembed/) - lightweight local embeddings
- [Streamlit](https://streamlit.io/) - chat UI
- [PDFium](https://pdfium.googlesource.com/pdfium/) via pypdfium2 - PDF text extraction

## Credits

Based on [RagBase](https://github.com/curiousily/ragbase) by Venelin Valkov (MIT License).
