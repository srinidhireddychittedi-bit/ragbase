"""Persist uploaded files to disk under a content-addressed name."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class StoredFile:
    name: str
    """Original file name as shown to the user."""
    path: Path
    sha256: str


def safe_filename(name: str) -> str:
    """Strip directories and unsafe characters from a user-supplied name."""
    base = Path(name).name
    cleaned = _UNSAFE.sub("_", base).strip("._")
    return cleaned or "document.pdf"


def save_upload(name: str, data: bytes, directory: Path) -> StoredFile:
    """Write ``data`` to ``directory``; identical content is stored only once."""
    digest = hashlib.sha256(data).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest[:16]}_{safe_filename(name)}"
    if not path.exists():
        path.write_bytes(data)
    return StoredFile(name=name, path=path, sha256=digest)
