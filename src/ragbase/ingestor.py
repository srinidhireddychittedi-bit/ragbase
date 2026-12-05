"""Turn PDF files into chunked documents and load them into a vector store."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragbase.embeddings import Embedder
from ragbase.vector_store import VectorStore

_WHITESPACE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _WHITESPACE.sub(" ", text)
    return _BLANK_LINES.sub("\n\n", text).strip()


def load_pdf(path: Path, source_name: str | None = None) -> list[Document]:
    """Extract one Document per non-empty page, keeping file and page metadata."""
    import pypdfium2 as pdfium

    source = source_name or path.name
    pdf = pdfium.PdfDocument(str(path))
    try:
        pages = []
        for index in range(len(pdf)):
            page = pdf[index]
            text_page = page.get_textpage()
            try:
                text = clean_text(text_page.get_text_range())
            finally:
                text_page.close()
                page.close()
            if text:
                pages.append(
                    Document(page_content=text, metadata={"source": source, "page": index + 1})
                )
        return pages
    finally:
        pdf.close()


def split_documents(
    documents: Iterable[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(list(documents))
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = i
    return chunks


class Ingestor:
    def __init__(self, embedder: Embedder, chunk_size: int = 1024, chunk_overlap: int = 128):
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest(self, files: Iterable[tuple[Path, str]]) -> VectorStore:
        """Ingest ``(path, display_name)`` pairs. Raises ValueError if no text is found."""
        pages: list[Document] = []
        for path, name in files:
            pages.extend(load_pdf(path, source_name=name))
        if not pages:
            raise ValueError(
                "No text could be extracted. Scanned PDFs need OCR before they can be used."
            )
        chunks = split_documents(pages, self.chunk_size, self.chunk_overlap)
        store = VectorStore(self.embedder)
        store.add_documents(chunks)
        return store
