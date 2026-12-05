"""Chat model factory: local Ollama or hosted Groq."""

from __future__ import annotations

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
            max_retries=2,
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
    )


def describe_llm(settings: Settings) -> str:
    if settings.resolved_provider is LLMProvider.GROQ:
        return f"Groq · {settings.groq_model}"
    return f"Ollama · {settings.ollama_model}"
