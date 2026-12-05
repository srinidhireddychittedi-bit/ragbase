"""Agent mode: tool loop, tool budget, evidence numbering and the tools themselves."""

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from ragbase.agent import DocumentAgent, DocumentLibrary, Evidence, build_tools
from ragbase.chain import QAChain
from tests.helpers import answer_reply, fake_model, make_pdf, stored, tool_reply

PASSAGE = Document(
    page_content="Emperor penguins breed in Antarctica.",
    metadata={"source": "animals.pdf", "page": 1},
)


class StaticRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return self.documents


@pytest.fixture
def library(tmp_path: Path) -> DocumentLibrary:
    pdf = make_pdf(
        tmp_path / "animals.pdf",
        ["Emperor penguins breed in Antarctica.", "", "Camels store fat in their humps."],
    )
    return DocumentLibrary([stored(pdf)])


def make_agent(llm, library, retriever=None, max_tool_calls=5):
    retriever = retriever or StaticRetriever([PASSAGE])
    return DocumentAgent(
        llm, retriever, library, QAChain(llm, retriever), max_tool_calls=max_tool_calls
    )


def test_agent_researches_then_answers_with_validated_structure(library):
    llm = fake_model(
        tool_reply("list_documents", {}, "c1"),
        tool_reply("search_documents", {"query": "where do penguins breed", "k": 3}, "c2"),
        AIMessage(content="I have enough evidence."),
        answer_reply(
            "They breed in Antarctica [1].",
            citations=[
                {
                    "source_id": 1,
                    "file": "animals.pdf",
                    "page": 1,
                    "quote": "Emperor penguins breed in Antarctica.",
                }
            ],
        ),
    )
    result = make_agent(llm, library).ask("Where do penguins breed?")

    assert [c.name for c in result.tool_calls] == ["list_documents", "search_documents"]
    assert result.tool_calls[1].args == {"query": "where do penguins breed", "k": 3}
    assert "animals.pdf (2 pages with text)" in result.tool_calls[0].result_preview
    assert result.sources == [PASSAGE]  # the evidence the tools showed the model
    assert result.answer.answerable
    assert result.unverified_quotes == []
    # Each tool result went back to the model as a ToolMessage with the matching id.
    second_turn = llm.prompts[1]
    assert isinstance(second_turn[-1], ToolMessage) and second_turn[-1].tool_call_id == "c1"


def test_tool_budget_is_enforced(library):
    calls = [tool_reply("list_documents", {}, f"c{i}") for i in range(10)]
    llm = fake_model(*calls[:3], answer_reply(answerable=False, citations=[]))
    agent = make_agent(llm, library, max_tool_calls=2)
    result = agent.ask("q")
    assert len(result.tool_calls) == 2


def test_extra_calls_in_one_turn_are_refused_but_answered(library):
    turn = AIMessage(
        content="",
        tool_calls=[{"name": "list_documents", "args": {}, "id": f"c{i}"} for i in range(3)],
    )
    run = make_agent(fake_model(turn), library, max_tool_calls=2).research("q")
    assert len(run.tool_calls) == 2
    tool_messages = [m for m in run.messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 3  # every call id got a reply
    assert "budget used up" in tool_messages[-1].content


def test_no_evidence_means_refusal_without_answer_call(library):
    llm = fake_model(AIMessage(content="The documents don't cover this."))
    result = make_agent(llm, library, retriever=StaticRetriever([])).ask("Stock price?")
    assert result.answer.answerable is False
    assert len(llm.prompts) == 1  # only the agent turn; no answer-generation call


def test_unknown_tool_and_bad_arguments_do_not_crash(library):
    llm = fake_model(
        tool_reply("delete_everything", {}, "c1"),
        tool_reply("get_page", {"file": "animals.pdf"}, "c2"),  # missing "page"
        AIMessage(content="done"),
    )
    result = make_agent(llm, library, retriever=StaticRetriever([])).ask("q")
    assert "Unknown tool" in result.tool_calls[0].result_preview
    assert "Tool error" in result.tool_calls[1].result_preview


# --- the tools on their own -----------------------------------------------------


def tools_for(library, llm=None, retriever=None):
    evidence = Evidence()
    tools = build_tools(library, retriever or StaticRetriever([PASSAGE]), llm, evidence)
    return {t.name: t for t in tools}, evidence


def test_get_page(library):
    tools, evidence = tools_for(library)
    text = tools["get_page"].invoke({"file": "animals.pdf", "page": 3})
    assert text.startswith("[1] animals.pdf p.3\nCamels")
    assert evidence.documents[0].metadata["page"] == 3
    assert "no text or does not exist" in tools["get_page"].invoke(
        {"file": "animals.pdf", "page": 2}
    )
    assert "Unknown file" in tools["get_page"].invoke({"file": "x.pdf", "page": 1})


def test_search_reuses_numbers_for_passages_already_seen(library):
    tools, evidence = tools_for(library)
    first = tools["search_documents"].invoke({"query": "penguins"})
    again = tools["search_documents"].invoke({"query": "penguins again", "k": 50})
    assert first.startswith("[1]") and again.startswith("[1]")
    assert len(evidence.documents) == 1


def test_summarize_document_uses_the_llm_and_is_not_citable(library):
    llm = fake_model(AIMessage(content="A short document about animals."))
    tools, evidence = tools_for(library, llm=llm)
    summary = tools["summarize_document"].invoke({"file": "animals.pdf"})
    assert "A short document about animals." in summary
    assert "Camels store fat" in llm.prompts[0][0].content  # the document text was sent
    assert evidence.documents == []
