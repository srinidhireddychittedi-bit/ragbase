"""Settings: defaults, environment overrides and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from ragbase.config import LLMProvider, Settings


def test_provider_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert Settings(_env_file=None).resolved_provider is LLMProvider.OLLAMA


def test_groq_key_selects_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    settings = Settings(_env_file=None)
    assert settings.resolved_provider is LLMProvider.GROQ
    assert settings.groq_api_key.get_secret_value() == "test-key"


def test_explicit_provider_wins(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("RAGBASE_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("RAGBASE_CHUNK_SIZE", "512")
    settings = Settings(_env_file=None)
    assert settings.resolved_provider is LLMProvider.OLLAMA
    assert settings.chunk_size == 512


# --- Regression tests for settings validation --------------------------------


@pytest.mark.parametrize(
    "env, message",
    [
        ({"RAGBASE_CHUNK_SIZE": "500", "RAGBASE_CHUNK_OVERLAP": "500"}, "chunk_overlap"),
        ({"RAGBASE_RETRIEVER_K": "0"}, "retriever_k"),
        ({"RAGBASE_RETRIEVER_K": "2", "RAGBASE_RERANK_TOP_N": "4"}, "rerank_top_n"),
        ({"RAGBASE_HISTORY_MESSAGES": "-1"}, "history_messages"),
        ({"RAGBASE_TEMPERATURE": "5"}, "temperature"),
        ({"RAGBASE_LLM_PROVIDER": "openai"}, "llm_provider"),
        ({"RAGBASE_LLM_PROVIDER": "groq"}, "GROQ_API_KEY"),
    ],
)
def test_invalid_settings_are_rejected(monkeypatch, env, message):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_groq_key_means_no_key(monkeypatch, value):
    # Copying .env.example used to switch the app to Groq with a placeholder key.
    monkeypatch.setenv("GROQ_API_KEY", value)
    settings = Settings(_env_file=None)
    assert settings.groq_api_key is None
    assert settings.resolved_provider is LLMProvider.OLLAMA


def test_env_example_does_not_enable_groq(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_example = Path(__file__).parents[1] / ".env.example"
    assert Settings(_env_file=env_example).resolved_provider is LLMProvider.OLLAMA


def test_retrieval_mode(monkeypatch):
    from ragbase.config import RetrievalMode

    assert Settings(_env_file=None).retrieval_mode is RetrievalMode.HYBRID
    monkeypatch.setenv("RAGBASE_RETRIEVAL_MODE", "vector")
    assert Settings(_env_file=None).retrieval_mode is RetrievalMode.VECTOR
    monkeypatch.setenv("RAGBASE_RETRIEVAL_MODE", "keyword")
    with pytest.raises(ValidationError, match="retrieval_mode"):
        Settings(_env_file=None)
