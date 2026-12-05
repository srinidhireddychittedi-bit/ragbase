"""Question answering over retrieved context, returning a validated, structured Answer.

Flow for one question:
1. (optional) rewrite a follow-up into a standalone search query
2. retrieve passages (hybrid search, rerank, ...)
3. ask the LLM for an ``Answer`` via structured output; retry once if it's malformed
4. validate the answer against the passages that were actually retrieved
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from ragbase.query_rewriter import QueryRewriter
from ragbase.schemas import Answer, Citation

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a careful assistant that answers questions about the user's documents.

Rules:
- Use only the context passages below. Each one is labelled with a number, the file name \
and the page, like [1] report.pdf p.3.
- Cite every passage you use inline as [1], [2], and list it in `citations` with a short \
quote copied exactly from that passage.
- If the context does not contain the answer, set `answerable` to false, leave \
`citations` empty and say briefly that the documents don't cover it. Never guess or use \
outside knowledge.
- Keep answers concise; use Markdown where it helps.

Context:
{context}"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

NOT_FOUND = "I couldn't find this in your documents."
MALFORMED = "Sorry, I couldn't produce a reliable answer. Please try rephrasing the question."

# Recent turns are sent to the LLM for follow-up questions. Both the number of
# messages (``history_messages``) and the length of each one are capped, so a long
# conversation can't overflow the model's context window.
MAX_HISTORY_MESSAGE_CHARS = 2000
_CITATION = re.compile(r"\[(\d+)\]")
# Some models (e.g. gpt-oss) write citations as 【2】 or 【2†L1-L4】 (with a line range)
# instead of [2].
_ALT_CITATION = re.compile(r"【\s*(\d+)\s*(?:†[^】]*)?】")
_SPACES = re.compile(r"\s+")


class SupportsRetrieve(Protocol):
    def retrieve(self, query: str) -> list[Document]: ...


def format_source(document: Document) -> str:
    source = document.metadata.get("source", "document")
    page = document.metadata.get("page")
    return f"{source} p.{page}" if page else str(source)


def format_context(documents: Sequence[Document]) -> str:
    if not documents:
        return "(no relevant passages found)"
    return "\n\n".join(
        f"[{i}] {format_source(doc)}\n{doc.page_content}" for i, doc in enumerate(documents, 1)
    )


def to_messages(history: Sequence[dict]) -> list[BaseMessage]:
    """Convert ``{"role", "content"}`` dicts (as kept by the UI) into LangChain messages."""
    messages: list[BaseMessage] = []
    for item in history:
        content = item["content"]
        if len(content) > MAX_HISTORY_MESSAGE_CHARS:
            content = content[:MAX_HISTORY_MESSAGE_CHARS] + " [...]"
        if item["role"] == "user":
            messages.append(HumanMessage(content))
        elif item["role"] == "assistant":
            messages.append(AIMessage(content))
    return messages


def invalid_citations(text: str, source_count: int) -> list[int]:
    """Citation numbers like ``[7]`` in ``text`` that don't match any of the sources shown."""
    cited = {int(n) for n in _CITATION.findall(text)}
    return sorted(n for n in cited if not 1 <= n <= source_count)


def _normalise(text: str) -> str:
    return _SPACES.sub(" ", text).strip().lower()


@dataclass
class QAResult:
    answer: Answer
    sources: list[Document]
    search_query: str
    dropped_citations: list[int] = field(default_factory=list)
    """source_ids the model cited that weren't in the context (removed from the answer)."""
    unverified_quotes: list[int] = field(default_factory=list)
    """source_ids whose quote does not appear verbatim in the passage."""
    attempts: int = 1
    fallback: bool = False
    """True when the model never produced a valid Answer and a safe default was used."""
    tool_calls: list[Any] = field(default_factory=list)
    """Tool calls made in agent mode (see ragbase.agent.ToolCallRecord)."""


def validate_answer(answer: Answer, sources: Sequence[Document]) -> QAResult:
    """Check an Answer against the passages it was generated from.

    - citations pointing at passages that don't exist are dropped and reported
    - file and page are taken from the real passage, never from the model
    - quotes that don't occur in the passage are flagged (a cheap hallucination signal)
    - an unanswerable answer carries no citations; a "grounded" answer with no valid
      citation is downgraded to low confidence
    """
    citations: list[Citation] = []
    dropped: list[int] = []
    unverified: list[int] = []
    seen: set[int] = set()
    for citation in answer.citations if answer.answerable else []:
        sid = citation.source_id
        if not 1 <= sid <= len(sources):
            dropped.append(sid)
            continue
        if sid in seen:
            continue
        seen.add(sid)
        source = sources[sid - 1]
        if _normalise(citation.quote) not in _normalise(source.page_content):
            unverified.append(sid)
        citations.append(
            Citation(
                source_id=sid,
                file=str(source.metadata.get("source", citation.file)),
                page=source.metadata.get("page"),
                quote=citation.quote,
            )
        )
    # Inline [n] markers in the text can be wrong even when `citations` is fine.
    text = _ALT_CITATION.sub(r"[\1]", answer.answer)
    dropped.extend(n for n in invalid_citations(text, len(sources)) if n not in dropped)

    confidence = answer.confidence
    if answer.answerable and not citations:
        confidence = "low"
    checked = answer.model_copy(
        update={"answer": text, "citations": citations, "confidence": confidence}
    )
    return QAResult(
        answer=checked,
        sources=list(sources),
        search_query="",
        dropped_citations=sorted(dropped),
        unverified_quotes=unverified,
    )


class AnswerGenerator:
    """Get an ``Answer`` from the LLM via structured output, retrying once if malformed."""

    def __init__(self, llm: BaseChatModel, max_attempts: int = 2) -> None:
        # include_raw=True returns parse errors instead of raising, so we can retry.
        self._structured = llm.with_structured_output(Answer, include_raw=True)
        self.max_attempts = max_attempts

    def generate(
        self, question: str, history: Sequence[BaseMessage], sources: Sequence[Document]
    ) -> tuple[Answer, int, bool]:
        """Return ``(answer, attempts, fallback_used)``. Network errors propagate."""
        messages = _PROMPT.format_messages(
            context=format_context(sources), history=list(history), question=question
        )
        result: dict[str, Any] = {}
        for attempt in range(1, self.max_attempts + 1):
            # include_raw=True always returns {"raw", "parsed", "parsing_error"}.
            result = cast(dict[str, Any], self._structured.invoke(messages))
            if result.get("parsed") is not None:
                return result["parsed"], attempt, False
            error = result.get("parsing_error")
            logger.warning("Malformed structured answer (attempt %d): %s", attempt, error)
            # Tell the model what went wrong. A plain human message is used because
            # some APIs reject an assistant tool call without a matching tool result.
            messages = [
                *messages,
                HumanMessage(
                    f"Your previous reply did not match the required format ({error}). "
                    "Reply again using the Answer schema exactly."
                ),
            ]
        return _fallback_answer(result.get("raw")), self.max_attempts, True


def _fallback_answer(raw: object) -> Answer:
    """Best effort when the model never returned a valid Answer."""
    text = raw.content if isinstance(raw, AIMessage) and isinstance(raw.content, str) else ""
    text = text.strip()
    # Raw JSON (from JSON mode) isn't useful to show; plain prose is.
    if text and not text.startswith(("{", "[")):
        return Answer(answer=text, citations=[], confidence="low", answerable=True)
    return Answer(answer=MALFORMED, citations=[], confidence="low", answerable=False)


class QAChain:
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: SupportsRetrieve,
        history_messages: int = 6,
        rewriter: QueryRewriter | None = None,
    ):
        self.retriever = retriever
        self.history_messages = history_messages
        self.rewriter = rewriter
        self.generator = AnswerGenerator(llm)

    def recent(self, history: Sequence[dict]) -> list[dict]:
        return list(history)[-self.history_messages :] if self.history_messages > 0 else []

    def ask(self, question: str, history: Sequence[dict] = ()) -> QAResult:
        recent = self.recent(history)
        query = self.rewriter.rewrite(question, recent) if self.rewriter else question
        sources = self.retriever.retrieve(query)
        return self.answer_from_sources(question, recent, sources, query)

    def answer_from_sources(
        self,
        question: str,
        recent: Sequence[dict],
        sources: Sequence[Document],
        search_query: str,
    ) -> QAResult:
        if not sources:
            # Nothing retrieved: refuse without spending an LLM call (and without
            # giving the model a chance to answer from its own knowledge).
            answer = Answer(answer=NOT_FOUND, citations=[], confidence="high", answerable=False)
            result = validate_answer(answer, [])
        else:
            answer, attempts, fallback = self.generator.generate(
                question, to_messages(recent), sources
            )
            result = validate_answer(answer, sources)
            result.attempts, result.fallback = attempts, fallback
        result.search_query = search_query
        return result
