"""Structured answers: generation, retry, validation and refusing unanswerable questions."""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from ragbase.chain import (
    MALFORMED,
    NOT_FOUND,
    QAChain,
    format_context,
    format_source,
    invalid_citations,
    to_messages,
    validate_answer,
)
from ragbase.schemas import Answer, Citation
from tests.helpers import answer_reply, fake_model, tool_reply


class StaticRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return self.documents


DOCS = [
    Document(
        page_content="Penguins live in Antarctica. They eat krill.",
        metadata={"source": "a.pdf", "page": 2},
    ),
    Document(page_content="Camels store fat in their humps.", metadata={"source": "b.pdf"}),
]


# --- formatting and history ----------------------------------------------------


def test_format_source_and_context():
    assert format_source(DOCS[0]) == "a.pdf p.2"
    assert format_source(DOCS[1]) == "b.pdf"
    context = format_context(DOCS)
    assert context.startswith("[1] a.pdf p.2\nPenguins")
    assert "[2] b.pdf" in context
    assert format_context([]) == "(no relevant passages found)"


def test_to_messages_skips_unknown_roles_and_truncates():
    messages = to_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "x" * 10_000},
            {"role": "system", "content": "ignored"},
        ]
    )
    assert [type(m) for m in messages] == [HumanMessage, AIMessage]
    assert len(messages[1].content) < 2100


def test_history_window():
    chain = QAChain(fake_model(), StaticRetriever([]), history_messages=2)
    history = [{"role": "user", "content": str(i)} for i in range(5)]
    assert [m["content"] for m in chain.recent(history)] == ["3", "4"]
    assert QAChain(fake_model(), StaticRetriever([]), history_messages=0).recent(history) == []


def test_invalid_citations():
    text = "Penguins live in Antarctica [1][2]. Also see [5] and [0]. Not a cite: [a]."
    assert invalid_citations(text, source_count=2) == [0, 5]


# --- structured answers ---------------------------------------------------------


def test_structured_answer_end_to_end():
    retriever = StaticRetriever(DOCS)
    llm = fake_model(answer_reply())
    result = QAChain(llm, retriever).ask("Where do penguins live?")
    assert result.answer.answerable
    assert result.answer.confidence == "high"
    assert [c.source_id for c in result.answer.citations] == [1]
    assert result.sources == DOCS
    assert result.search_query == "Where do penguins live?"
    assert (result.attempts, result.fallback) == (1, False)
    # The LLM saw the numbered context.
    system_prompt = llm.prompts[0][0].content
    assert "[1] a.pdf p.2" in system_prompt


def test_malformed_answer_is_retried_once():
    bad = tool_reply("Answer", {"answer": "x", "confidence": "very sure", "answerable": True})
    llm = fake_model(bad, answer_reply())
    result = QAChain(llm, StaticRetriever(DOCS)).ask("q")
    assert (result.attempts, result.fallback) == (2, False)
    # The retry tells the model what was wrong.
    assert "did not match the required format" in llm.prompts[1][-1].content


def test_falls_back_after_two_malformed_answers():
    bad = tool_reply("Answer", {"answer": "x"})
    result = QAChain(fake_model(bad, bad), StaticRetriever(DOCS)).ask("q")
    assert result.fallback and result.attempts == 2
    assert result.answer.answer == MALFORMED
    assert not result.answer.answerable
    assert result.answer.citations == []


def test_fallback_keeps_plain_prose_but_not_raw_json():
    prose = AIMessage(content="Penguins live in Antarctica.")
    result = QAChain(fake_model(prose, prose), StaticRetriever(DOCS)).ask("q")
    assert result.fallback
    assert result.answer.answer == "Penguins live in Antarctica."
    assert result.answer.confidence == "low"

    raw_json = AIMessage(content='{"answer": "broken')
    result = QAChain(fake_model(raw_json, raw_json), StaticRetriever(DOCS)).ask("q")
    assert result.answer.answer == MALFORMED


# --- refusing when the context doesn't contain the answer ----------------------


def test_unanswerable_question_is_refused_not_invented():
    reply = answer_reply(
        answer="The documents don't say what penguins cost.",
        citations=[{"source_id": 1, "file": "a.pdf", "page": 2, "quote": "Penguins"}],
        confidence="high",
        answerable=False,
    )
    result = QAChain(fake_model(reply), StaticRetriever(DOCS)).ask("How much does a penguin cost?")
    assert result.answer.answerable is False
    assert result.answer.citations == []  # a refusal cites nothing


def test_no_retrieved_passages_refuses_without_calling_the_llm():
    llm = fake_model()  # no scripted replies: any call would fail
    result = QAChain(llm, StaticRetriever([])).ask("What is the capital of France?")
    assert result.answer.answerable is False
    assert result.answer.answer == NOT_FOUND
    assert llm.prompts == []


# --- validating citations against the retrieved context -----------------------


def answer_with(citations, text="Answer [1].", confidence="high"):
    return Answer(answer=text, citations=citations, confidence=confidence, answerable=True)


def test_citations_to_missing_sources_are_dropped():
    answer = answer_with(
        [
            Citation(source_id=1, file="a.pdf", page=2, quote="They eat krill."),
            Citation(source_id=7, file="made-up.pdf", page=9, quote="anything"),
        ],
        text="Krill [1], and more [7].",
    )
    result = validate_answer(answer, DOCS)
    assert [c.source_id for c in result.answer.citations] == [1]
    assert result.dropped_citations == [7]


def test_full_width_citation_markers_are_normalised():
    # gpt-oss writes 【1】 instead of [1]; out-of-range ones must still be caught.
    answer = answer_with(
        [Citation(source_id=1, file="a.pdf", page=2, quote="They eat krill.")],
        text="Krill 【1】 and fish【 9 】.",
    )
    result = validate_answer(answer, DOCS)
    assert result.answer.answer == "Krill [1] and fish[9]."
    assert result.dropped_citations == [9]


def test_full_width_citation_markers_with_line_ranges_are_normalised():
    # gpt-oss also writes 【1†L1-L4】, seen in the app with a real NIST PDF.
    answer = answer_with(
        [Citation(source_id=1, file="a.pdf", page=2, quote="They eat krill.")],
        text="Krill【1†L1-L4】【2†L3】.",
    )
    assert validate_answer(answer, DOCS).answer.answer == "Krill[1][2]."


def test_file_and_page_come_from_the_source_not_the_model():
    answer = answer_with([Citation(source_id=2, file="wrong.pdf", page=99, quote="humps")])
    [citation] = validate_answer(answer, DOCS).answer.citations
    assert (citation.file, citation.page) == ("b.pdf", None)


def test_quotes_not_in_the_passage_are_flagged():
    answer = answer_with(
        [
            Citation(source_id=1, file="a.pdf", quote="penguins   LIVE in antarctica."),
            Citation(source_id=2, file="b.pdf", quote="Camels can fly."),
        ]
    )
    assert validate_answer(answer, DOCS).unverified_quotes == [2]


def test_answer_without_valid_citations_gets_low_confidence():
    answer = answer_with([Citation(source_id=9, file="x", quote="x")], confidence="high")
    assert validate_answer(answer, DOCS).answer.confidence == "low"
