# syntax=docker/dockerfile:1
# One image for both entry points: the Streamlit UI (default) and the REST API.
#   docker build -t ragbase .
#   docker run -p 8501:8501 -e GROQ_API_KEY=... -v ragbase-data:/data ragbase
#   docker run -p 8000:8000 -e RAGBASE_API_KEY=... ragbase \
#       uvicorn ragbase.api:app --host 0.0.0.0 --port 8000

ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm

# --- build stage: install dependencies into a virtualenv ----------------------------
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
# Dependencies first, so editing the source doesn't reinstall them.
COPY requirements.txt .
RUN grep -v '^-e' requirements.txt > requirements.lock && pip install -r requirements.lock
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps .

# --- runtime stage: no build tools, non-root user -------------------------------------
FROM ${PYTHON_IMAGE} AS runtime
RUN useradd --create-home --uid 10001 ragbase \
    && mkdir /data && chown ragbase:ragbase /data
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RAGBASE_DATA_DIR=/data \
    RAGBASE_LOG_FORMAT=json \
    RAGBASE_HEALTHCHECK_URL=http://127.0.0.1:8501/_stcore/health
WORKDIR /app
COPY --chown=ragbase:ragbase app.py ./
COPY --chown=ragbase:ragbase .streamlit ./.streamlit
USER ragbase
# Uploads, the SQLite database, the on-disk index and downloaded models.
VOLUME ["/data"]
EXPOSE 8501 8000
# The API container overrides RAGBASE_HEALTHCHECK_URL with its /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(os.environ['RAGBASE_HEALTHCHECK_URL'], timeout=4)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
