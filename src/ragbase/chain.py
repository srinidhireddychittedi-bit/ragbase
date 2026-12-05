"""Question answering over retrieved context, with conversation history."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from ragbase.retriever import Retriever

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about the user's documents.

Use only the context below to answer. Each passage is labelled with a number, the file name and \
the page, like [1] report.pdf p.3. Cite the passages you use with their number in square \
brackets, e.g. [1] or [2][3].

If the context does not contain the answer, say you could not find it in the documents. \
Do not make anything up. Keep answers concise and use Markdown where it helps.

Context:
{context}"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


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
        if item["role"] == "user":
            messages.append(HumanMessage(item["content"]))
        elif item["role"] == "assistant":
            messages.append(AIMessage(item["content"]))
    return messages


@dataclass
class Answer:
    sources: list[Document]
    tokens: Iterator[str] = field(repr=False)


class QAChain:
    def __init__(self, llm: BaseChatModel, retriever: Retriever, history_messages: int = 6):
        self.retriever = retriever
        self.history_messages = history_messages
        self._chain = _PROMPT | llm | StrOutputParser()

    def _inputs(self, question: str, history: Sequence[dict], sources: list[Document]) -> dict:
        recent = list(history)[-self.history_messages :] if self.history_messages > 0 else []
        return {
            "context": format_context(sources),
            "history": to_messages(recent),
            "question": question,
        }

    def stream(self, question: str, history: Sequence[dict] = ()) -> Answer:
        """Retrieve sources, then return them together with a stream of answer tokens."""
        sources = self.retriever.retrieve(question)
        tokens = self._chain.stream(self._inputs(question, history, sources))
        return Answer(sources=sources, tokens=tokens)

    def invoke(self, question: str, history: Sequence[dict] = ()) -> tuple[str, list[Document]]:
        sources = self.retriever.retrieve(question)
        return self._chain.invoke(self._inputs(question, history, sources)), sources
