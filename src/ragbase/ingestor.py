"""Turn PDF files into chunked documents and load them into a vector store."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragbase.uploader import StoredFile
from ragbase.vector_store import VectorStore

_WHITESPACE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")
# PDFium reports a word hyphenated across a line break with U+FFFE where the hyphen
# was ("Aug\ufffemented"). Left in, it splits the word for both BM25 and embeddings.
_SOFT_HYPHEN = re.compile("\ufffe[ \t]*(?:\r?\n)?")


class DocumentError(ValueError):
    """A document could not be used; the message is safe to show to the user."""


def clean_text(text: str) -> str:
    text = _SOFT_HYPHEN.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _WHITESPACE.sub(" ", text)
    return _BLANK_LINES.sub("\n\n", text).strip()


def load_pdf(path: Path, source_name: str | None = None, max_pages: int = 500) -> list[Document]:
    """Extract one Document per non-empty page, keeping file and page metadata."""
    import pypdfium2 as pdfium

    source = source_name or path.name
    try:
        pdf = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as error:
        # Empty, truncated, non-PDF and password-protected files all end up here.
        raise DocumentError(
            f"Could not open '{source}'. It may be damaged or password-protected."
        ) from error
    try:
        if len(pdf) > max_pages:
            raise DocumentError(f"'{source}' has {len(pdf)} pages; the limit is {max_pages}.")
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


def count_pages(path: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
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
        chunk.metadata["chunk"] = i  # position within the file, used for chunk IDs
    return chunks


@dataclass
class IngestResult:
    file_hashes: list[str]
    """Hashes of the files that have text in the index (new and previously indexed)."""
    new_files: list[str] = field(default_factory=list)
    """Files embedded during this call."""
    reused_files: list[str] = field(default_factory=list)
    """Files whose content was already indexed, so nothing was embedded."""
    files_without_text: list[str] = field(default_factory=list)
    """Files that opened fine but had no extractable text (usually scanned PDFs)."""
    new_chunks: int = 0


class Ingestor:
    def __init__(
        self,
        store: VectorStore,
        chunk_size: int = 1024,
        chunk_overlap: int = 128,
        max_pages: int = 500,
    ):
        self.store = store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_pages = max_pages

    def ingest(self, files: Iterable[StoredFile]) -> IngestResult:
        """Make sure every file is in the index, embedding only new content.

        Raises DocumentError if a file can't be opened, or if none of the files has text.
        Files without text are reported in the result rather than failing the batch.
        """
        result = IngestResult(file_hashes=[])
        for file in files:
            if self.store.has_file(file.sha256):
                result.reused_files.append(file.name)
                result.file_hashes.append(file.sha256)
                continue
            pages = load_pdf(file.path, source_name=file.name, max_pages=self.max_pages)
            if not pages:
                result.files_without_text.append(file.name)
                continue
            chunks = split_documents(pages, self.chunk_size, self.chunk_overlap)
            result.new_chunks += self.store.add_file_chunks(file.sha256, chunks)
            result.new_files.append(file.name)
            result.file_hashes.append(file.sha256)
        if not result.file_hashes:
            raise DocumentError(
                "No text could be extracted. Scanned PDFs need OCR before they can be used."
            )
        return result
