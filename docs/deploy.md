# Deploying RagBase

Hosted deployments use the Groq API for the LLM (a hosted Ollama needs a GPU machine).
The embedding and reranking models run on the CPU and are downloaded on first use
(about 100 MB). Memory: the app uses about 400 MB at idle and about 450 MB once the
models are loaded and a few documents are indexed (measured locally). Plan for at
least 1 GB of RAM; 512 MB is too tight.

| Option | Good for | Data survives restarts? |
| --- | --- | --- |
| [Streamlit Community Cloud](#streamlit-community-cloud) | A free public demo of the UI | No |
| [Render](#render) | UI or API from the Docker image | With a persistent disk |
| [Fly.io](#flyio) | UI or API from the Docker image, close to users | With a volume |
| [Docker Compose](#docker-compose-any-server) | Your own server: UI, API, Qdrant (and Ollama) | Yes |

Whatever you choose, set `GROQ_API_KEY` as a **secret** in the platform, never in the
repository. To run the API, also set `RAGBASE_API_KEY`.

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), choose **Create app**, pick the
   repository and branch, and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.12, and add this under **Secrets**:

   ```toml
   GROQ_API_KEY = "your-groq-key"
   ```

   Top-level secrets are also exposed as environment variables, which is where
   RagBase reads them.
4. Deploy. Streamlit Cloud installs `requirements.txt` (which installs RagBase itself
   through `-e .`) and uses the upload limit in `.streamlit/config.toml`.
5. Open the app, upload a PDF and ask a question. The first upload downloads the
   embedding and reranking models (97 MB), so it takes longer than later ones.
6. Put the app's URL in the README's **Live demo** line.

The file system is temporary: uploads, the index and the database are lost whenever
the app restarts or is redeployed. That suits a demo; use Render or Fly.io to keep data.

**What was checked:** a fresh clone, installed only from `requirements.txt` into a new
Python 3.11 environment and started with no `.env`, no cached models and only
`GROQ_API_KEY` set. It downloaded the models on first use, indexed a NIST PDF and
answered from it with Groq. CI's Docker job installs the same pinned
`requirements.txt` on Python 3.12 (Debian), as Streamlit Cloud does. A log line warning
about unauthenticated Hugging Face downloads is harmless.

## Render

1. **New > Web Service**, connect the repository; Render detects the `Dockerfile`.
2. Choose an instance with at least 1 GB of RAM.
3. Environment variables:

   | Key | Value |
   | --- | --- |
   | `GROQ_API_KEY` | your key (as a secret) |
   | `PORT` | `8501` (the port Streamlit listens on in the image) |

4. **Health check path**: `/_stcore/health`.
5. To keep data, add a **persistent disk** mounted at `/data`.

For the API instead of the UI, create a second web service from the same repository
with the start command
`uvicorn ragbase.api:app --host 0.0.0.0 --port 8000`, `PORT=8000`, health check path
`/health`, and a `RAGBASE_API_KEY` secret. Two services can't share one disk, so to
run both, give them a shared Qdrant (`RAGBASE_QDRANT_URL`, e.g. Qdrant Cloud) and
Postgres (`RAGBASE_DATABASE_URL`) instead of the local files.

## Fly.io

```sh
fly launch --no-deploy                       # detects the Dockerfile, writes fly.toml
fly volumes create ragbase_data --size 1     # 1 GB for uploads, index and database
fly secrets set GROQ_API_KEY=your-groq-key
```

Then edit `fly.toml`:

```toml
[http_service]
  internal_port = 8501
  force_https = true

[[http_service.checks]]
  path = "/_stcore/health"
  interval = "30s"
  timeout = "5s"

[[mounts]]
  source = "ragbase_data"
  destination = "/data"

[[vm]]
  memory = "1gb"
```

and run `fly deploy`. For the API, use `internal_port = 8000`, the health check
path `/health`, a `RAGBASE_API_KEY` secret, and
`[processes] app = "uvicorn ragbase.api:app --host 0.0.0.0 --port 8000"`.

## Docker Compose (any server)

```sh
cp .env.example .env        # set GROQ_API_KEY and RAGBASE_API_KEY
docker compose up -d --build
```

This starts the UI (port 8501), the API (port 8000) and a Qdrant server; uploads and
the SQLite database live in the `ragbase-data` volume. For a fully local setup, add
`--profile ollama` and pull a model once with
`docker compose exec ollama ollama pull llama3.1:8b`.

Put a reverse proxy with HTTPS (Caddy, nginx, Traefik) in front of both ports before
exposing them to the internet.

## Operations

- **Logs** are JSON lines in the image (`RAGBASE_LOG_FORMAT=json`). Each line of one
  API request or UI question shares a `request_id`; the API returns it in the
  `X-Request-ID` header, so a user's error report can be matched to the logs.
- **LLM failures** are retried with backoff (`RAGBASE_LLM_MAX_RETRIES`, default 2):
  rate limits and server errors on Groq, connection failures on Ollama.
- **Upload limits**: `RAGBASE_MAX_UPLOAD_MB` per file and `RAGBASE_MAX_UPLOAD_FILES` per
  request. The API rejects oversized requests from their `Content-Length` before
  reading them. The UI's own limit is `maxUploadSize` in `.streamlit/config.toml`
  (or `STREAMLIT_SERVER_MAX_UPLOAD_SIZE`); keep the two in step.
- **Health checks**: the UI serves `/_stcore/health`, the API `/health` (which also
  checks the database and the vector store). The image's `HEALTHCHECK`
  (`python -m ragbase.healthcheck`) passes if either answers, so the same image works
  for both; set `RAGBASE_HEALTHCHECK_URL` to check one specific URL.
