"""Regression tests: LLM failures become actionable messages, and calls have timeouts."""

import groq
import httpx
import ollama
import pytest
from pydantic import SecretStr

from ragbase.config import Settings
from ragbase.errors import friendly_error
from ragbase.model import create_llm

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def groq_error(cls, status):
    return cls("error", response=httpx.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "error, expected",
    [
        (httpx.ConnectError("[Errno 61] Connection refused"), "ollama serve"),
        (httpx.ReadTimeout("timed out"), "within 120 seconds"),
        (ollama.ResponseError("model 'llama3.1:8b' not found", 404), "ollama pull llama3.1:8b"),
        (
            ollama.ResponseError(
                "registry.ollama.ai/library/gemma2:9b does not support tools", 400
            ),
            "agent mode",
        ),
        (groq_error(groq.AuthenticationError, 401), "GROQ_API_KEY"),
        (groq_error(groq.RateLimitError, 429), "rate limit"),
        (groq_error(groq.NotFoundError, 404), "RAGBASE_GROQ_MODEL"),
        (groq.APIConnectionError(request=REQUEST), "internet connection"),
        (groq.APITimeoutError(request=REQUEST), "within 120 seconds"),
        (RuntimeError("boom"), "RuntimeError"),
    ],
)
def test_friendly_error(error, expected):
    message = friendly_error(error, Settings(_env_file=None))
    assert expected in message
    assert "Traceback" not in message


def test_ollama_client_has_timeout(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm = create_llm(Settings(_env_file=None, request_timeout=7))
    assert llm.client_kwargs["timeout"] == 7


def test_groq_client_has_timeout_and_retries():
    settings = Settings(_env_file=None, groq_api_key=SecretStr("test-key"), request_timeout=9)
    llm = create_llm(settings)
    assert llm.request_timeout == 9
    assert llm.max_retries == 2


def test_retries_follow_the_setting(monkeypatch):
    groq_llm = create_llm(
        Settings(_env_file=None, groq_api_key=SecretStr("test-key"), llm_max_retries=5)
    )
    assert groq_llm.max_retries == 5
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ollama_llm = create_llm(Settings(_env_file=None, llm_max_retries=3))
    assert ollama_llm.sync_client_kwargs["transport"]._pool._retries == 3
    assert ollama_llm.async_client_kwargs["transport"]._pool._retries == 3
