"""Retriever pipeline stages, each tested through its small interface."""

import pytest
from langchain_core.documents import Document

from ragbase.bm25 import BM25Index, tokenize
from ragbase.retriever import (
    HybridSearcher,
    Retriever,
    VectorSearcher,
    _is_yes,
    reciprocal_rank_fusion,
)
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


# --- BM25 and hybrid search ----------------------------------------------------


def doc(text: str, chunk_id: str | None = None) -> Document:
    return Document(page_content=text, metadata={"chunk_id": chunk_id or text})


def test_tokenize_lowercases_and_drops_stop_words():
    assert tokenize("What is the SKU-4471 of the Widget?") == ["sku", "4471", "widget"]


def test_bm25_prefers_rare_exact_terms():
    index = BM25Index(
        [doc("the error code is E1234 in the logs"), doc("errors happen in logs a lot")]
        + [doc(f"logs filler {i}") for i in range(5)]
    )
    assert index.search("E1234", k=3)[0].page_content.startswith("the error code is E1234")
    assert index.search("nonexistent", k=3) == []
    assert index.search("the of", k=3) == []  # only stop words


def test_bm25_saturates_term_frequency_and_normalises_length():
    index = BM25Index([doc("apple"), doc("apple apple apple apple apple " + "x " * 50)])
    short, long_ = index.score(["apple"], 0), index.score(["apple"], 1)
    assert short > long_  # one hit in a short chunk beats many hits in a long one


def test_bm25_on_empty_corpus():
    assert BM25Index([]).search("anything", k=3) == []


def test_reciprocal_rank_fusion():
    a, b, c = doc("a"), doc("b"), doc("c")
    fused = reciprocal_rank_fusion([[a, b], [b, c]], k=60)
    # b is in both lists, so it wins; a (rank 1) beats c (rank 2).
    assert [d.page_content for d in fused] == ["b", "a", "c"]
    assert fused[0].metadata["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)


class ListSearcher:
    def __init__(self, docs):
        self.docs = docs

    def search(self, query, k):
        return self.docs[:k]


def test_hybrid_searcher_fuses_and_dedupes():
    shared = doc("shared", "id-1")
    vector = ListSearcher([doc("semantic"), shared])
    keyword = ListSearcher([doc("shared", "id-1"), doc("exact")])
    results = HybridSearcher([vector, keyword]).search("q", k=3)
    assert [d.page_content for d in results][0] == "shared"
    assert len(results) == 3


def test_hybrid_finds_exact_token_that_vector_search_misses(embedder):
    # The hashing embedder can't relate "E1234" to anything; BM25 can.
    texts = ["error E1234 means the disk is full", "general troubleshooting advice"]
    texts += [f"unrelated note number {i}" for i in range(20)]
    store = VectorStore(embedder)
    store.add_file_chunks("h", [Document(page_content=t) for t in texts])
    keyword = BM25Index(store.documents(["h"]))
    vector = VectorSearcher(store, ["h"])
    hybrid = HybridSearcher([vector, keyword])
    query = "what does E1234 mean"
    assert not any("E1234" in d.page_content for d in vector.search(query, k=3))
    assert any("E1234" in d.page_content for d in hybrid.search(query, k=3))
