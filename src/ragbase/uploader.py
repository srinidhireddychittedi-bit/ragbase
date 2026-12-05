"""Validate uploaded files and persist them to disk under a content-addressed name."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# \w is Unicode-aware in Python 3, so names like "報告.pdf" or "résumé.pdf" survive.
_UNSAFE = re.compile(r"[^\w.-]+")
# Most filesystems cap a name at 255 bytes; leave room for the hash prefix.
_MAX_NAME_BYTES = 150
_PDF_MAGIC = b"%PDF-"


class UploadError(ValueError):
    """An upload was rejected; the message is safe to show to the user."""


@dataclass(frozen=True)
class StoredFile:
    name: str
    """Original file name as shown to the user."""
    path: Path
    sha256: str


def safe_filename(name: str) -> str:
    """Strip directories and unsafe characters from a user-supplied name.

    Keeps Unicode letters and the file extension, and caps the length in bytes.
    """
    # Treat Windows separators as separators too, then keep only the last part.
    base = Path(name.replace("\\", "/")).name
    base = unicodedata.normalize("NFC", base)
    cleaned = _UNSAFE.sub("_", base).strip("._")
    if not cleaned:
        return "document.pdf"
    stem, dot, suffix = cleaned.rpartition(".")
    if not dot:  # no extension at all
        stem, suffix = cleaned, ""
    suffix = f".{suffix}" if suffix else ""
    # Truncate the stem on a character boundary so the UTF-8 encoding stays valid.
    while stem and len((stem + suffix).encode()) > _MAX_NAME_BYTES:
        stem = stem[:-1]
    return (stem or "document") + suffix


def validate_upload(name: str, data: bytes, max_bytes: int) -> None:
    """Reject empty, oversized or non-PDF uploads before anything touches the disk."""
    if not data:
        raise UploadError(f"'{name}' is empty.")
    if len(data) > max_bytes:
        size_mb = len(data) / 1024 / 1024
        limit_mb = max_bytes / 1024 / 1024
        raise UploadError(f"'{name}' is {size_mb:.1f} MB; the limit is {limit_mb:.0f} MB.")
    # The PDF spec lets the header appear anywhere in the first 1024 bytes.
    if _PDF_MAGIC not in data[:1024]:
        raise UploadError(f"'{name}' is not a PDF file.")


def save_upload(name: str, data: bytes, directory: Path) -> StoredFile:
    """Write ``data`` to ``directory``; identical content is stored only once."""
    digest = hashlib.sha256(data).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest[:16]}_{safe_filename(name)}"
    if not path.exists():
        # Write to a temp file and rename, so a crash or a concurrent reader
        # never sees a half-written PDF.
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return StoredFile(name=name, path=path, sha256=digest)


def store_uploads(
    uploads: Iterable[tuple[str, bytes]], directory: Path, max_bytes: int
) -> tuple[list[StoredFile], list[str]]:
    """Validate, save and de-duplicate ``(name, data)`` uploads.

    Returns the unique stored files and a list of user-facing problems
    (rejected files and skipped duplicates). One bad file doesn't block the rest.
    """
    stored: list[StoredFile] = []
    problems: list[str] = []
    seen_hashes: set[str] = set()
    for name, data in uploads:
        try:
            validate_upload(name, data, max_bytes)
        except UploadError as error:
            problems.append(str(error))
            continue
        # The same content under two names would put every chunk in the index twice.
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen_hashes:
            problems.append(f"'{name}' has the same content as another file; skipped.")
            continue
        seen_hashes.add(digest)
        stored.append(save_upload(name, data, directory))
    return stored, problems
