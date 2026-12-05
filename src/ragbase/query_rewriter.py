"""Rewrite follow-up questions into standalone search queries.

Retrieval only sees the query text. A follow-up such as "what about page 3?" or
"how long does it take?" has no useful keywords or meaning on its own, so search
returns noise. Before retrieving, we ask the LLM to fold the needed context from
the conversation into a self-contained query. The answer prompt still gets the
user's original question plus the history; only retrieval uses the rewrite.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

# Older answers matter less for rewriting than for answering; keep the prompt short.
_MAX_CHARS_PER_MESSAGE = 500
_MAX_QUERY_CHARS = 500

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite the user's latest question into a standalone search query for a "
            "document search engine. Use the conversation to resolve references such as "
            "'it', 'that', 'the second one' or 'what about page 3'. Keep names, numbers, "
            "file names and page numbers. If the question is already standalone, return it "
            "unchanged. Reply with the query only: no explanation, no quotes.",
        ),
        ("human", "Conversation:\n{conversation}\n\nLatest question: {question}"),
    ]
)


class QueryRewriter(Protocol):
    def rewrite(self, question: str, history: Sequence[dict]) -> str: ...


def format_conversation(history: Sequence[dict]) -> str:
    lines = []
    for message in history:
        role = "User" if message["role"] == "user" else "Assistant"
        content = message["content"]
        if len(content) > _MAX_CHARS_PER_MESSAGE:
            content = content[:_MAX_CHARS_PER_MESSAGE] + " [...]"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def clean_query(text: str) -> str:
    """Keep the first non-empty line, without surrounding quotes or a 'Query:' label."""
    for line in text.strip().splitlines():
        line = line.strip().strip("\"'`").strip()
        if line.lower().startswith(("query:", "search query:")):
            line = line.split(":", 1)[1].strip().strip("\"'`")
        if line:
            return line
    return ""


class LLMQueryRewriter:
    def __init__(self, llm: BaseChatModel) -> None:
        self._chain = _PROMPT | llm | StrOutputParser()

    def rewrite(self, question: str, history: Sequence[dict]) -> str:
        if not history:  # the first question has nothing to resolve; skip the LLM call
            return question
        try:
            output = self._chain.invoke(
                {"conversation": format_conversation(history), "question": question}
            )
        except Exception:
            # Rewriting is an optimisation: if it fails, search with the original
            # question rather than failing the whole answer.
            logger.warning("Query rewriting failed; using the original question", exc_info=True)
            return question
        query = clean_query(output)
        if not query or len(query) > _MAX_QUERY_CHARS:
            return question
        return query
