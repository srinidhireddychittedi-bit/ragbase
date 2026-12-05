from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from ragbase.chain import (
    MAX_HISTORY_MESSAGE_CHARS,
    QAChain,
    format_context,
    format_source,
    invalid_citations,
    to_messages,
)


class StaticRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return self.documents


DOCS = [
    Document(page_content="Penguins live in Antarctica.", metadata={"source": "a.pdf", "page": 2}),
    Document(page_content="No page here.", metadata={"source": "b.pdf"}),
]


def test_format_source_and_context():
    assert format_source(DOCS[0]) == "a.pdf p.2"
    assert format_source(DOCS[1]) == "b.pdf"
    context = format_context(DOCS)
    assert context.startswith("[1] a.pdf p.2\nPenguins")
    assert "[2] b.pdf" in context
    assert format_context([]) == "(no relevant passages found)"


def test_to_messages_skips_unknown_roles():
    messages = to_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "system", "content": "ignored"},
        ]
    )
    assert [type(m) for m in messages] == [HumanMessage, AIMessage]


def test_stream_returns_sources_and_tokens():
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="They live in Antarctica [1].")]))
    retriever = StaticRetriever(DOCS)
    answer = QAChain(llm, retriever).stream("Where do penguins live?")
    assert answer.sources == DOCS
    assert "".join(answer.tokens) == "They live in Antarctica [1]."
    assert retriever.queries == ["Where do penguins live?"]


def test_history_is_trimmed():
    chain = QAChain(
        GenericFakeChatModel(messages=iter([])), StaticRetriever([]), history_messages=2
    )
    history = [{"role": "user", "content": str(i)} for i in range(5)]
    inputs = chain._inputs("q", history, [])
    assert [m.content for m in inputs["history"]] == ["3", "4"]


# --- Regression tests for history size and citations --------------------------


def test_long_history_messages_are_truncated():
    [message] = to_messages([{"role": "assistant", "content": "x" * 10_000}])
    assert len(message.content) <= MAX_HISTORY_MESSAGE_CHARS + 10


def test_history_zero_sends_nothing():
    chain = QAChain(
        GenericFakeChatModel(messages=iter([])), StaticRetriever([]), history_messages=0
    )
    assert chain._inputs("q", [{"role": "user", "content": "old"}], [])["history"] == []


def test_invalid_citations():
    text = "Penguins live in Antarctica [1][2]. Also see [5] and [0]. Not a cite: [a]."
    assert invalid_citations(text, source_count=2) == [0, 5]
    assert invalid_citations("No citations.", source_count=0) == []


def test_without_rewriter_the_question_is_the_search_query():
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    answer = QAChain(llm, StaticRetriever(DOCS)).stream("Where do penguins live?")
    assert answer.search_query == "Where do penguins live?"
