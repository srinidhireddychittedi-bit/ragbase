import json

from langchain_core.documents import Document

from ragbase.agent import ToolCallRecord
from ragbase.chain import QAResult
from ragbase.presentation import result_to_message
from ragbase.schemas import Answer, Citation


def test_result_to_message_is_json_serialisable_and_marks_cited_sources():
    sources = [
        Document(
            page_content="Penguins live in Antarctica.", metadata={"source": "a.pdf", "page": 1}
        ),
        Document(page_content="Unrelated.", metadata={"source": "b.pdf", "page": 4}),
    ]
    answer = Answer(
        answer="In Antarctica [1].",
        citations=[Citation(source_id=1, file="a.pdf", page=1, quote="Penguins live")],
        confidence="high",
        answerable=True,
    )
    result = QAResult(
        answer=answer,
        sources=sources,
        search_query="where do penguins live",
        dropped_citations=[5],
        tool_calls=[ToolCallRecord("search_documents", {"query": "x"}, "[1] ...", 3.2)],
    )
    message = result_to_message(result)
    json.dumps(message)  # storable as-is
    assert [s["cited"] for s in message["sources"]] == [True, False]
    assert message["sources"][0]["quote"] == "Penguins live"
    assert message["citations"] == [
        {"source_id": 1, "file": "a.pdf", "page": 1, "quote": "Penguins live"}
    ]
    assert message["sources"][1]["label"] == "b.pdf p.4"
    assert any("[5]" in w for w in message["warnings"])
    assert message["tool_calls"][0]["name"] == "search_documents"
