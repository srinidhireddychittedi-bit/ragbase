"""Retriever pipeline stages, each tested through its small interface."""

import pytest
from langchain_core.documents import Document

from ragbase.retriever import Retriever, VectorSearcher, _is_yes
from ragbase.vector_store import VectorStore


class ReverseReranker:
    def rerank(self, query, documents, top_n):
        return list(reversed(documents))[:top_n]


class KeepFirstFilter:
    def filter(self, query, documents):
        return documents[:1]


@pytest.fixture
def searcher(embedder):
    store = VectorStore(embedder)
    store.add_file_chunks(
        "h", [Document(page_content=t) for t in ["red apple", "green apple", "blue sky", "sea"]]
    )
    return VectorSearcher(store, ["h"])


def test_retriever_pipeline_order(searcher):
    plain = Retriever(searcher, k=3, top_n=2).retrieve("apple")
    assert len(plain) == 2

    reranked = Retriever(searcher, k=3, reranker=ReverseReranker(), top_n=2).retrieve("apple")
    assert reranked[0].page_content == searcher.search("apple", k=3)[-1].page_content

    filtered = Retriever(searcher, k=3, top_n=3, llm_filter=KeepFirstFilter()).retrieve("apple")
    assert len(filtered) == 1


@pytest.mark.parametrize(
    "verdict, expected",
    [("YES", True), ("yes.", True), ("**Yes**", True), ("NO", False), ("Not sure", False)],
)
def test_is_yes(verdict, expected):
    assert _is_yes(verdict) is expected
