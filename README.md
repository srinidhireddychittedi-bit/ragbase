# RagBase - Private Chat with Your Documents

> Completely local RAG with a chat UI. Upload PDFs, ask questions, get answers with cited sources.

RagBase extracts the text from your PDFs, indexes it in an in-memory vector database, and
answers questions with a local LLM (Ollama) or, optionally, the Groq API. Nothing leaves your
machine unless you choose Groq.

## Features

- Chat with one or more PDFs at once, with conversation memory
- Answers cite their sources as `[1]`, `[2]`, and each answer lists the file and page it came from
- Runs fully locally: Ollama for the LLM, FastEmbed for embeddings, FlashRank for reranking
- Optional Groq API for fast hosted inference (used automatically when `GROQ_API_KEY` is set)
- Re-uploading the same files reuses the existing index instead of rebuilding it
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

Fetch the LLM (`gemma2:9b` by default) and start Ollama:

```sh
ollama pull gemma2:9b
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
PDFs ──► Ingestor ──► Qdrant (in memory)
          │  pypdfium2 text per page
          │  recursive character splitter
          │  FastEmbed embeddings
          ▼
Question ──► Retriever ──► QA chain ──► streamed answer + sources
              │ vector search (top k)      │ prompt with context, page labels
              │ FlashRank rerank (top n)   │ and recent chat history
              │ optional LLM relevance     │ Ollama or Groq
              │ filter
```

| Module | Purpose |
| --- | --- |
| `src/ragbase/config.py` | All settings, loaded from env vars / `.env` |
| `src/ragbase/uploader.py` | Stores uploads under content-hashed, sanitized names |
| `src/ragbase/ingestor.py` | PDF text extraction (with page numbers) and chunking |
| `src/ragbase/embeddings.py` | FastEmbed wrapper |
| `src/ragbase/vector_store.py` | Qdrant collection: add and search documents |
| `src/ragbase/retriever.py` | Vector search → rerank → optional LLM filter |
| `src/ragbase/model.py` | Creates the Ollama or Groq chat model |
| `src/ragbase/chain.py` | Prompt, history handling and answer streaming |
| `src/ragbase/pipeline.py` | Wires everything together |
| `app.py` | Streamlit UI |

## Configuration

Set any of these in the environment or in `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Description |
| --- | --- | --- |
| `RAGBASE_LLM_PROVIDER` | auto | `ollama` or `groq`; auto picks Groq when `GROQ_API_KEY` is set |
| `RAGBASE_OLLAMA_MODEL` | `gemma2:9b` | Ollama model name |
| `RAGBASE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `GROQ_API_KEY` | | Groq API key |
| `RAGBASE_GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `RAGBASE_TEMPERATURE` | `0.0` | Sampling temperature |
| `RAGBASE_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any FastEmbed text model |
| `RAGBASE_CHUNK_SIZE` / `RAGBASE_CHUNK_OVERLAP` | `1024` / `128` | Chunking, in characters |
| `RAGBASE_RETRIEVER_K` | `8` | Passages fetched from the vector store |
| `RAGBASE_RERANK_ENABLED` | `true` | Rerank passages with FlashRank |
| `RAGBASE_RERANK_TOP_N` | `4` | Passages kept after reranking |
| `RAGBASE_LLM_FILTER_ENABLED` | `false` | Ask the LLM to drop irrelevant passages (slower) |
| `RAGBASE_HISTORY_MESSAGES` | `6` | Previous messages sent with each question |
| `RAGBASE_CONVERSATION_MESSAGES_LIMIT` | `0` | Max messages per conversation (0 = no limit) |
| `RAGBASE_DATA_DIR` | `.ragbase` | Where uploads and downloaded models are stored |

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
