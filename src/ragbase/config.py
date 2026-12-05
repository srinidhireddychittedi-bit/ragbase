"""Application settings, loaded from environment variables and an optional `.env` file.

Every setting can be overridden with an environment variable prefixed with
``RAGBASE_`` (for example ``RAGBASE_LLM_PROVIDER=groq``). ``GROQ_API_KEY`` is
read without the prefix so existing `.env` files keep working.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    GROQ = "groq"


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
    ollama_model: str = "gemma2:9b"
    ollama_base_url: str = "http://localhost:11434"
    groq_model: str = "llama-3.3-70b-versatile"
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY", "RAGBASE_GROQ_API_KEY"),
    )
    temperature: float = 0.0
    max_tokens: int = 2048

    # --- Ingestion -----------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 1024
    chunk_overlap: int = 128

    # --- Retrieval -----------------------------------------------------------
    retriever_k: int = 8
    rerank_enabled: bool = True
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_top_n: int = 4
    llm_filter_enabled: bool = False

    # --- Storage & UI --------------------------------------------------------
    data_dir: Path = Path(".ragbase")
    history_messages: int = 6
    conversation_messages_limit: int = 0

    @property
    def resolved_provider(self) -> LLMProvider:
        if self.llm_provider is not None:
            return self.llm_provider
        return LLMProvider.GROQ if self.groq_api_key else LLMProvider.OLLAMA

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    return Settings()
