from pathlib import Path

import pytest
from langchain_core.documents import Document

from ragbase.ingestor import Ingestor, clean_text, load_pdf, split_documents
from ragbase.retriever import Retriever, _is_yes
from ragbase.vector_store import VectorStore
from tests.conftest import make_pdf


def test_clean_text_collapses_whitespace():
    assert clean_text("a \t b\r\n\n\n\nc\x00") == "a b\n\nc"


def test_load_pdf_keeps_page_numbers_and_skips_empty_pages(sample_pdf: Path):
    pages = load_pdf(sample_pdf, source_name="Animals.pdf")
    assert [p.metadata["page"] for p in pages] == [1, 2]
    assert all(p.metadata["source"] == "Animals.pdf" for p in pages)
    assert "Emperor penguins" in pages[0].page_content


def test_split_documents_respects_chunk_size():
    doc = Document(page_content="word " * 500, metadata={"source": "x.pdf", "page": 3})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["page"] == 3 for c in chunks)
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))


def test_ingest_and_search(sample_pdf: Path, embedder):
    store = Ingestor(embedder, chunk_size=200, chunk_overlap=0).ingest([(sample_pdf, "a.pdf")])
    assert store.count() >= 2
    top = store.search("where do emperor penguins breed", k=1)[0]
    assert top.metadata["page"] == 1
    assert "score" in top.metadata


def test_ingest_rejects_pdf_without_text(tmp_path: Path, embedder):
    blank = make_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(ValueError, match="No text"):
        Ingestor(embedder).ingest([(blank, "blank.pdf")])


class ReverseReranker:
    def rerank(self, query, documents, top_n):
        return list(reversed(documents))[:top_n]


class KeepFirstFilter:
    def filter(self, query, documents):
        return documents[:1]


def test_retriever_pipeline_order(embedder):
    store = VectorStore(embedder)
    store.add_documents(
        [Document(page_content=t) for t in ["red apple", "green apple", "blue sky", "sea"]]
    )
    plain = Retriever(store, k=3, top_n=2).retrieve("apple")
    assert len(plain) == 2

    reranked = Retriever(store, k=3, reranker=ReverseReranker(), top_n=2).retrieve("apple")
    assert reranked[0].page_content == store.search("apple", k=3)[-1].page_content

    filtered = Retriever(store, k=3, top_n=3, llm_filter=KeepFirstFilter()).retrieve("apple")
    assert len(filtered) == 1


@pytest.mark.parametrize(
    "verdict, expected",
    [("YES", True), ("yes.", True), ("**Yes**", True), ("NO", False), ("Not sure", False)],
)
def test_is_yes(verdict, expected):
    assert _is_yes(verdict) is expected
