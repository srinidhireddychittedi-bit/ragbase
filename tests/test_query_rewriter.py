"""Query rewriting for follow-up questions, with fake LLMs (no network)."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from ragbase.chain import QAChain
from ragbase.query_rewriter import LLMQueryRewriter, clean_query, format_conversation
from tests.helpers import answer_reply
from tests.helpers import fake_model as fake_model_tools

HISTORY = [
    {"role": "user", "content": "What does the 2023 annual report say about revenue?"},
    {"role": "assistant", "content": "Revenue grew 12% [1]."},
]


def fake_llm(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(AIMessage(content=r) for r in replies))


class FailingLLM(GenericFakeChatModel):
    def _generate(self, *args, **kwargs):
        raise ConnectionError("LLM is down")


def test_follow_up_is_rewritten():
    rewriter = LLMQueryRewriter(fake_llm("2023 annual report revenue on page 3"))
    assert rewriter.rewrite("what about page 3?", HISTORY) == "2023 annual report revenue on page 3"


def test_first_question_skips_the_llm():
    # An exhausted fake LLM would raise if it were called.
    assert LLMQueryRewriter(fake_llm()).rewrite("What is RAG?", []) == "What is RAG?"


def test_falls_back_to_original_on_failure_or_bad_output():
    question = "what about page 3?"
    failing = LLMQueryRewriter(FailingLLM(messages=iter([])))
    assert failing.rewrite(question, HISTORY) == question
    assert LLMQueryRewriter(fake_llm("   ")).rewrite(question, HISTORY) == question
    assert LLMQueryRewriter(fake_llm("x" * 600)).rewrite(question, HISTORY) == question


def test_clean_query():
    assert clean_query('"revenue in 2023"') == "revenue in 2023"
    assert clean_query("Query: revenue in 2023\nBecause the user asked...") == "revenue in 2023"
    assert clean_query("\n\n  revenue  \n") == "revenue"


def test_format_conversation_truncates_long_messages():
    text = format_conversation([{"role": "assistant", "content": "y" * 2000}])
    assert text.startswith("Assistant: ")
    assert len(text) < 600


class RecordingRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return [Document(page_content="Revenue grew 12%.", metadata={"page": 3})]


class StubRewriter:
    def __init__(self):
        self.history = None

    def rewrite(self, question, history):
        self.history = history
        return "standalone query"


def test_chain_retrieves_with_rewrite_but_answers_original_question():
    retriever, rewriter = RecordingRetriever(), StubRewriter()
    llm = fake_model_tools(answer_reply("Revenue grew 12% [1].", citations=[]))
    chain = QAChain(llm, retriever, history_messages=1, rewriter=rewriter)
    result = chain.ask("what about page 3?", HISTORY)
    assert retriever.queries == ["standalone query"]
    assert result.search_query == "standalone query"
    assert rewriter.history == HISTORY[-1:]  # same history window as the answer prompt
    assert llm.prompts[0][-1].content == "what about page 3?"


def test_without_rewriter_the_question_is_the_search_query():
    retriever = RecordingRetriever()
    QAChain(fake_model_tools(answer_reply()), retriever).ask("What grew?")
    assert retriever.queries == ["What grew?"]
