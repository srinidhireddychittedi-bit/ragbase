"""Chat model factory: local Ollama or hosted Groq."""

from __future__ import annotations

import httpx
from langchain_core.language_models import BaseChatModel

from ragbase.config import LLMProvider, Settings


def create_llm(settings: Settings) -> BaseChatModel:
    provider = settings.resolved_provider
    if provider is LLMProvider.GROQ:
        if settings.groq_api_key is None:
            raise ValueError("GROQ_API_KEY must be set to use the Groq provider.")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout=settings.request_timeout,
            # The Groq SDK retries 429s, 5xx and connection errors with exponential
            # backoff and jitter, and honours the server's Retry-After header.
            max_retries=settings.llm_max_retries,
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        num_predict=settings.max_tokens,
        keep_alive="1h",
        # Without a timeout a stuck Ollama server would hang the UI forever.
        client_kwargs={"timeout": settings.request_timeout},
        # Retry failed connections (e.g. Ollama still starting) with backoff. Timeouts
        # aren't retried: a local model that timed out would most likely time out again.
        sync_client_kwargs={"transport": httpx.HTTPTransport(retries=settings.llm_max_retries)},
        async_client_kwargs={
            "transport": httpx.AsyncHTTPTransport(retries=settings.llm_max_retries)
        },
    )


def describe_llm(settings: Settings) -> str:
    if settings.resolved_provider is LLMProvider.GROQ:
        return f"Groq · {settings.groq_model}"
    return f"Ollama · {settings.ollama_model}"
