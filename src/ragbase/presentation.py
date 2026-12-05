"""Turn a QAResult into a plain, JSON-serialisable chat message for display or storage."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ragbase.chain import QAResult, format_source


def result_to_message(result: QAResult) -> dict[str, Any]:
    answer = result.answer
    quotes = {c.source_id: c.quote for c in answer.citations}
    sources = [
        {
            "id": i,
            "label": format_source(doc),
            "content": doc.page_content,
            "cited": i in quotes,
            "quote": quotes.get(i),
        }
        for i, doc in enumerate(result.sources, start=1)
    ]
    warnings = []
    if result.dropped_citations:
        cited = ", ".join(f"[{n}]" for n in result.dropped_citations)
        warnings.append(f"The answer cited {cited}, which is not among the sources.")
    if result.unverified_quotes:
        ids = ", ".join(f"[{n}]" for n in result.unverified_quotes)
        warnings.append(f"The quote for {ids} was not found word-for-word in that source.")
    if result.fallback:
        warnings.append("The model's reply was malformed, so this answer wasn't validated.")
    return {
        "role": "assistant",
        "content": answer.answer,
        "answerable": answer.answerable,
        "confidence": answer.confidence,
        "citations": [citation.model_dump() for citation in answer.citations],
        "search_query": result.search_query,
        "sources": sources,
        "warnings": warnings,
        "tool_calls": [asdict(call) for call in result.tool_calls],
    }
