"""Agent mode: the LLM decides which tools to call to research a question.

A hand-written tool-calling loop, no agent framework:

1. The model gets the question and four tools. Each turn it may call tools; we run
   them and send back the results. At most ``max_tool_calls`` calls are executed.
2. Every passage a tool shows the model is numbered and kept as evidence.
3. When the model stops calling tools (or the budget runs out), the final answer is
   produced by the same structured ``AnswerGenerator`` as normal mode, over the
   collected evidence. So agent answers get the same schema, citation validation
   and "not answerable" handling as everything else.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool

from ragbase.chain import QAChain, QAResult, SupportsRetrieve, format_source, to_messages
from ragbase.ingestor import DocumentError, load_pdf
from ragbase.uploader import StoredFile

logger = logging.getLogger(__name__)

AGENT_PROMPT = """You are a research assistant with tools for searching the user's PDF \
documents. Use them to gather the passages needed to answer the user's question:
- list_documents to see which files are loaded,
- search_documents to find relevant passages (try different wordings if needed),
- get_page to read a whole page when a passage is cut off or the user names a page,
- summarize_document for questions about a document as a whole.
You may make at most {max_calls} tool calls. When you have enough evidence, or the \
documents clearly don't contain the answer, reply with a one-line note and no tool calls; \
the final answer is written from the evidence you gathered."""

_MAX_PAGE_CHARS = 4000
_MAX_SUMMARY_INPUT_CHARS = 12_000
_RESULT_PREVIEW_CHARS = 300


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    result_preview: str
    duration_ms: float


class Evidence:
    """Passages shown to the model, numbered in the order it first saw them."""

    def __init__(self) -> None:
        self.documents: list[Document] = []
        self._ids: dict[tuple[str, Any, str], int] = {}

    def add(self, document: Document) -> int:
        # Same file + page + text means the same passage: reuse its number.
        key = (
            str(document.metadata.get("source")),
            document.metadata.get("page"),
            document.page_content,
        )
        if key not in self._ids:
            self.documents.append(document)
            self._ids[key] = len(self.documents)
        return self._ids[key]

    def format(self, documents: Sequence[Document]) -> str:
        if not documents:
            return "No matching passages."
        return "\n\n".join(
            f"[{self.add(doc)}] {format_source(doc)}\n{doc.page_content}" for doc in documents
        )


class DocumentLibrary:
    """Read-only access to the PDFs loaded in this conversation, by file name."""

    def __init__(self, files: Sequence[StoredFile], max_pages: int = 500) -> None:
        self.files = {f.name: f for f in files}
        self.max_pages = max_pages
        self._pages: dict[str, list[Document]] = {}

    def pages(self, name: str) -> list[Document]:
        if name not in self.files:
            raise KeyError(name)
        if name not in self._pages:  # parse each PDF at most once
            self._pages[name] = load_pdf(self.files[name].path, name, self.max_pages)
        return self._pages[name]


def build_tools(
    library: DocumentLibrary,
    retriever: SupportsRetrieve,
    llm: BaseChatModel,
    evidence: Evidence,
) -> list[BaseTool]:
    """Create the agent's tools. They close over this conversation's documents."""

    def unknown_file(file: str) -> str:
        return f"Unknown file '{file}'. Available files: {', '.join(library.files)}"

    @tool
    def list_documents() -> str:
        """List the loaded PDF files with their number of pages that contain text."""
        lines = []
        for name in library.files:
            try:
                lines.append(f"- {name} ({len(library.pages(name))} pages with text)")
            except DocumentError as error:
                lines.append(f"- {name} (unreadable: {error})")
        return "\n".join(lines) or "No documents are loaded."

    @tool
    def search_documents(query: str, k: int = 4) -> str:
        """Search all loaded documents and return the most relevant numbered passages.

        Args:
            query: What to look for; a full question or specific keywords.
            k: Maximum number of passages to return (1-8).
        """
        k = max(1, min(int(k), 8))
        return evidence.format(retriever.retrieve(query)[:k])

    @tool
    def get_page(file: str, page: int) -> str:
        """Return the full text of one page of a document.

        Args:
            file: The file name, exactly as listed by list_documents.
            page: The page number, starting at 1.
        """
        if file not in library.files:
            return unknown_file(file)
        for document in library.pages(file):
            if document.metadata["page"] == page:
                text = document.page_content[:_MAX_PAGE_CHARS]
                return evidence.format([Document(page_content=text, metadata=document.metadata)])
        return f"Page {page} of '{file}' has no text or does not exist."

    @tool
    def summarize_document(file: str) -> str:
        """Summarize a whole document in a few sentences (covers its first pages if long).

        Args:
            file: The file name, exactly as listed by list_documents.
        """
        if file not in library.files:
            return unknown_file(file)
        text = "\n\n".join(d.page_content for d in library.pages(file))
        prompt = (
            "Summarize this document in 3-5 sentences. Only use the text below.\n\n"
            + text[:_MAX_SUMMARY_INPUT_CHARS]
        )
        summary = llm.invoke([HumanMessage(prompt)]).content
        # A summary is the model's own words, not a source, so it isn't added to the
        # evidence; the agent should search for passages to cite.
        return f"Summary of {file} (not citable; search for passages to cite):\n{summary}"

    return [list_documents, search_documents, get_page, summarize_document]


@dataclass
class AgentRun:
    evidence: Evidence
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[BaseMessage] = field(default_factory=list)
    """The full transcript of the tool loop, for debugging."""


class DocumentAgent:
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: SupportsRetrieve,
        library: DocumentLibrary,
        answerer: QAChain,
        max_tool_calls: int = 5,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.library = library
        self.answerer = answerer
        self.max_tool_calls = max_tool_calls

    def research(self, question: str, history: Sequence[BaseMessage] = ()) -> AgentRun:
        evidence = Evidence()
        tools = {t.name: t for t in build_tools(self.library, self.retriever, self.llm, evidence)}
        model = self.llm.bind_tools(list(tools.values()))
        messages: list[BaseMessage] = [
            SystemMessage(AGENT_PROMPT.format(max_calls=self.max_tool_calls)),
            *history,
            HumanMessage(question),
        ]
        run = AgentRun(evidence=evidence, messages=messages)
        # Each round is one model turn; a turn can request several tool calls.
        for _ in range(self.max_tool_calls + 1):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                if len(run.tool_calls) >= self.max_tool_calls:
                    output = "Tool budget used up. Stop calling tools."
                else:
                    output = self._run_tool(tools, call, run)
                # Every tool call needs a matching ToolMessage, even skipped ones.
                messages.append(ToolMessage(output, tool_call_id=call["id"]))
            if len(run.tool_calls) >= self.max_tool_calls:
                break
        return run

    def _run_tool(self, tools: dict[str, BaseTool], call: ToolCall, run: AgentRun) -> str:
        name, args = call["name"], call.get("args", {})
        start = time.perf_counter()
        if name not in tools:
            output = f"Unknown tool '{name}'. Available: {', '.join(tools)}"
        else:
            try:
                output = str(tools[name].invoke(args))
            except Exception as error:  # bad arguments etc.: let the model recover
                logger.warning("Tool %s failed", name, exc_info=True)
                output = f"Tool error: {error}"
        duration_ms = (time.perf_counter() - start) * 1000
        record = ToolCallRecord(name, args, output[:_RESULT_PREVIEW_CHARS], round(duration_ms, 1))
        run.tool_calls.append(record)
        logger.info(
            "agent tool call %s",
            json.dumps({"tool": name, "args": args, "ms": record.duration_ms}, default=str),
        )
        return output

    def ask(self, question: str, history: Sequence[dict] = ()) -> QAResult:
        recent = self.answerer.recent(history)
        run = self.research(question, to_messages(recent))
        result = self.answerer.answer_from_sources(
            question, recent, run.evidence.documents, search_query=question
        )
        result.tool_calls = run.tool_calls
        return result
