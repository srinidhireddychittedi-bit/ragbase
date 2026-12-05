"""Translate exceptions from the LLM clients into messages a user can act on."""

from __future__ import annotations

import groq
import httpx
import ollama

from ragbase.config import Settings


def friendly_error(error: BaseException, settings: Settings) -> str:
    """Return a short, actionable message for a failure while answering."""
    # Groq SDK errors (checked first: some subclass httpx-style errors).
    if isinstance(error, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
    if isinstance(error, groq.RateLimitError):
        return "Groq's rate limit was reached. Wait a moment and try again."
    if isinstance(error, groq.APITimeoutError):
        return f"Groq did not answer within {settings.request_timeout:.0f} seconds. Try again."
    if isinstance(error, groq.APIConnectionError):
        return "Could not reach the Groq API. Check your internet connection."
    if isinstance(error, groq.NotFoundError):
        # Groq retires models over time; the 404 then names the configured model.
        return (
            f"Groq doesn't offer the model '{settings.groq_model}' (it may have been retired). "
            "Set RAGBASE_GROQ_MODEL to a current model: https://console.groq.com/docs/models"
        )
    if isinstance(error, groq.APIStatusError):
        return f"The Groq API returned an error (HTTP {error.status_code}). Try again later."

    # Ollama: the server returns 404 when the model hasn't been pulled yet.
    if isinstance(error, ollama.ResponseError) and error.status_code == 404:
        return (
            f"Ollama doesn't have the model '{settings.ollama_model}'. "
            f"Run `ollama pull {settings.ollama_model}` and try again."
        )
    if isinstance(error, ollama.ResponseError) and "does not support tools" in str(error):
        return (
            f"The Ollama model '{settings.ollama_model}' can't call tools, which agent mode "
            "needs. Turn agent mode off, or use a tool-capable model such as llama3.1:8b "
            "(the default) or qwen2.5:7b (RAGBASE_OLLAMA_MODEL)."
        )
    if isinstance(error, ollama.ResponseError):
        return f"Ollama returned an error: {error.error}"

    # Raw HTTP failures, which is how the Ollama client reports connection problems.
    if isinstance(error, httpx.TimeoutException):
        return f"The model did not answer within {settings.request_timeout:.0f} seconds."
    if isinstance(error, httpx.ConnectError | ConnectionError):
        return (
            f"Could not connect to Ollama at {settings.ollama_base_url}. "
            "Is it running? Start it with `ollama serve`."
        )
    return f"Something went wrong while answering ({type(error).__name__}). Please try again."
