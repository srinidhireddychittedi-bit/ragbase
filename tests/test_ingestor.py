"""PDF loading, chunking and incremental (hash-keyed) ingestion."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from ragbase.ingestor import DocumentError, Ingestor, clean_text, load_pdf, split_documents
from ragbase.vector_store import VectorStore
from tests.helpers import make_pdf, stored


def test_clean_text_collapses_whitespace():
    assert clean_text("a \t b\r\n\n\n\nc\x00") == "a b\n\nc"


def test_clean_text_joins_words_split_by_pdfium_soft_hyphens():
    # PDFium marks a line-break hyphen with U+FFFE, sometimes followed by the line break.
    assert clean_text("Retrieval Aug\ufffemented Gener\ufffe\r\nation") == (
        "Retrieval Augmented Generation"
    )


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
    store = VectorStore(embedder)
    result = Ingestor(store, chunk_size=200, chunk_overlap=0).ingest([stored(sample_pdf)])
    assert result.new_files == ["animals.pdf"]
    assert store.count() == result.new_chunks >= 2
    top = store.search("where do emperor penguins breed", k=1)[0]
    assert top.metadata["page"] == 1
    assert "score" in top.metadata


def test_unchanged_files_are_not_embedded_again(tmp_path: Path, sample_pdf: Path, embedder):
    store = VectorStore(embedder)
    ingestor = Ingestor(store, chunk_size=200, chunk_overlap=0)
    ingestor.ingest([stored(sample_pdf)])
    embedded_after_first = embedder.embedded_texts

    other = make_pdf(tmp_path / "other.pdf", ["Owls hunt at night."])
    result = ingestor.ingest([stored(sample_pdf), stored(other)])

    assert result.reused_files == ["animals.pdf"]
    assert result.new_files == ["other.pdf"]
    assert embedder.embedded_texts - embedded_after_first == result.new_chunks  # only new file
    assert len(result.file_hashes) == 2


def test_changed_file_is_embedded(tmp_path: Path, embedder):
    store = VectorStore(embedder)
    ingestor = Ingestor(store)
    path = make_pdf(tmp_path / "notes.pdf", ["Version one."])
    ingestor.ingest([stored(path)])
    make_pdf(path, ["Version two, edited."])  # same name, new content -> new hash
    assert ingestor.ingest([stored(path)]).new_files == ["notes.pdf"]


def test_ingest_rejects_pdf_without_text(tmp_path: Path, embedder):
    blank = make_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(DocumentError, match="No text"):
        Ingestor(VectorStore(embedder)).ingest([stored(blank)])


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 truncated garbage"])
def test_damaged_pdf_raises_friendly_error(tmp_path: Path, embedder, data):
    path = tmp_path / "broken.pdf"
    path.write_bytes(data)
    with pytest.raises(DocumentError, match="Could not open 'Broken.pdf'"):
        Ingestor(VectorStore(embedder)).ingest([stored(path, "Broken.pdf")])


def test_page_limit(sample_pdf: Path, embedder):
    with pytest.raises(DocumentError, match="limit is 2"):
        Ingestor(VectorStore(embedder), max_pages=2).ingest([stored(sample_pdf)])


def test_scanned_pdf_is_reported_not_fatal(tmp_path: Path, sample_pdf: Path, embedder):
    scanned = make_pdf(tmp_path / "scan.pdf", ["", ""])
    result = Ingestor(VectorStore(embedder)).ingest([stored(sample_pdf), stored(scanned)])
    assert result.files_without_text == ["scan.pdf"]
    assert result.new_chunks > 0
