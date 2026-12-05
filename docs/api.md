# REST API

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
[endpoints](#endpoints). The on-disk index can only be opened by one process at a
time, so to run the UI and the API together, start a Qdrant server
(`docker run -p 6333:6333 qdrant/qdrant`) and set `RAGBASE_QDRANT_URL=http://localhost:6333`
for both (Docker Compose does this for you).

## Endpoints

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

The UI and the API share one database (SQLite by default, Postgres via
`RAGBASE_DATABASE_URL`).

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
