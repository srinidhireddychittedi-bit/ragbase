# Configuration

Set any of these in the environment or in `.env` (see [`.env.example`](../.env.example)):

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
