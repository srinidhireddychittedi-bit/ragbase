"""Application settings, loaded from environment variables and an optional `.env` file.

Every setting can be overridden with an environment variable prefixed with
``RAGBASE_`` (for example ``RAGBASE_LLM_PROVIDER=groq``). ``GROQ_API_KEY`` is
read without the prefix so existing `.env` files keep working.

Invalid values fail fast with a pydantic ``ValidationError`` that names the
setting, instead of surfacing later as a confusing error deep in the pipeline.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    GROQ = "groq"


class RetrievalMode(str, Enum):
    VECTOR = "vector"
    HYBRID = "hybrid"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAGBASE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM -----------------------------------------------------------------
    llm_provider: LLMProvider | None = Field(
        default=None,
        description="ollama or groq. When unset, Groq is used if GROQ_API_KEY is set.",
    )
    ollama_model: str = Field(default="llama3.1:8b", min_length=1)
    ollama_base_url: str = "http://localhost:11434"
    groq_model: str = Field(default="openai/gpt-oss-120b", min_length=1)
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY", "RAGBASE_GROQ_API_KEY"),
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, gt=0)
    request_timeout: float = Field(default=120.0, gt=0, description="Seconds per LLM call.")
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Retries with backoff for failed LLM calls: rate limits and server "
        "errors on Groq, connection failures on Ollama.",
    )

    # --- Ingestion -----------------------------------------------------------
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    chunk_size: int = Field(default=1024, ge=100)
    chunk_overlap: int = Field(default=128, ge=0)
    max_upload_mb: float = Field(default=50.0, gt=0)
    max_pages: int = Field(default=500, gt=0)

    # --- Retrieval -----------------------------------------------------------
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    rrf_k: int = Field(default=60, gt=0)
    retriever_k: int = Field(default=8, gt=0)
    rerank_enabled: bool = True
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_top_n: int = Field(default=4, gt=0)
    llm_filter_enabled: bool = False
    agent_max_tool_calls: int = Field(default=5, ge=1, le=10)
    query_rewrite_enabled: bool = Field(
        default=True,
        description="Rewrite follow-up questions into standalone search queries.",
    )

    # --- Storage & UI --------------------------------------------------------
    data_dir: Path = Path(".ragbase")
    persist_index: bool = Field(
        default=True,
        description="Keep the vector index on disk so restarts don't re-embed documents.",
    )
    qdrant_url: str | None = Field(
        default=None,
        description="Use a Qdrant server (e.g. http://localhost:6333) instead of the local "
        "index, so the UI and the API can share one index.",
    )
    database_url: str | None = Field(
        default=None, description="SQLAlchemy URL; defaults to SQLite in data_dir."
    )

    # --- API -------------------------------------------------------------------
    api_key: SecretStr | None = Field(
        default=None, description="Required in the X-API-Key header for write endpoints."
    )
    max_upload_files: int = Field(default=20, gt=0, description="Files per upload.")
    log_level: str = Field(default="INFO", pattern=r"(?i)^(DEBUG|INFO|WARNING|ERROR)$")
    log_format: Literal["text", "json"] = "text"
    history_messages: int = Field(default=6, ge=0)
    conversation_messages_limit: int = Field(default=0, ge=0)

    @field_validator("groq_api_key", "api_key")
    @classmethod
    def _blank_key_is_none(cls, value: SecretStr | None) -> SecretStr | None:
        # `GROQ_API_KEY=` in a .env file must mean "no key", not "use Groq with an empty key".
        if value is None or not value.get_secret_value().strip():
            return None
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.rerank_top_n > self.retriever_k:
            raise ValueError("rerank_top_n cannot be larger than retriever_k")
        if self.llm_provider is LLMProvider.GROQ and self.groq_api_key is None:
            raise ValueError("RAGBASE_LLM_PROVIDER=groq needs GROQ_API_KEY to be set")
        return self

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'ragbase.db'}"

    @property
    def resolved_provider(self) -> LLMProvider:
        if self.llm_provider is not None:
            return self.llm_provider
        return LLMProvider.GROQ if self.groq_api_key else LLMProvider.OLLAMA

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    return Settings()
