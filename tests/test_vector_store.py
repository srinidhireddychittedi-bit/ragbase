"""Vector store: persistence, idempotent upserts and per-file filtering."""

from pathlib import Path

from langchain_core.documents import Document

from ragbase.vector_store import VectorStore, chunk_id, collection_name


def chunks(*texts: str) -> list[Document]:
    return [Document(page_content=t, metadata={"page": 1}) for t in texts]


def test_collection_name_depends_on_model_and_chunking():
    a = collection_name("BAAI/bge-small-en-v1.5", 1024, 128)
    assert a == "chunks_baai-bge-small-en-v1-5_1024_128"
    assert a != collection_name("BAAI/bge-small-en-v1.5", 512, 128)


def test_chunk_ids_are_deterministic():
    assert chunk_id("abc", 0) == chunk_id("abc", 0) != chunk_id("abc", 1)


def test_re_adding_a_file_does_not_duplicate(embedder):
    store = VectorStore(embedder)
    store.add_file_chunks("h1", chunks("red apple", "green apple"))
    store.add_file_chunks("h1", chunks("red apple", "green apple"))
    assert store.count() == 2


def test_search_and_documents_are_scoped_to_files(embedder):
    store = VectorStore(embedder)
    store.add_file_chunks("fruit", chunks("red apple", "green apple"))
    store.add_file_chunks("sky", chunks("blue sky"))
    assert store.has_file("fruit") and not store.has_file("missing")
    hits = store.search("apple sky", k=10, file_hashes=["sky"])
    assert [h.page_content for h in hits] == ["blue sky"]
    assert {d.page_content for d in store.documents(["fruit"])} == {"red apple", "green apple"}
    assert all("chunk_id" in d.metadata for d in store.documents())


def test_index_persists_across_restarts(tmp_path: Path, embedder):
    store = VectorStore(embedder, collection="c", path=tmp_path / "index")
    store.add_file_chunks("h1", chunks("penguins", "camels"))
    store.close()

    reopened = VectorStore(embedder, collection="c", path=tmp_path / "index")
    assert reopened.has_file("h1")
    assert reopened.count() == 2
    reopened.close()
