"""Uploads: file name sanitising, validation, de-duplication and storage."""

from pathlib import Path

import pytest

from ragbase.uploader import UploadError, safe_filename, save_upload, store_uploads, validate_upload


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("My Report (final).pdf") == "My_Report_final_.pdf"
    assert safe_filename("...") == "document.pdf"


def test_save_upload_is_content_addressed(tmp_path: Path):
    first = save_upload("a.pdf", b"same bytes", tmp_path)
    second = save_upload("b.pdf", b"same bytes", tmp_path)
    other = save_upload("a.pdf", b"different", tmp_path)
    assert first.sha256 == second.sha256 != other.sha256
    assert first.path.read_bytes() == b"same bytes"
    assert first.path.parent == tmp_path


# --- Regression tests for uploads ---------------------------------------------


PDF = b"%PDF-1.7\n..."


@pytest.mark.parametrize(
    "name, expected",
    [
        ("報告.pdf", "報告.pdf"),
        ("résumé.pdf", "résumé.pdf"),
        ("..\\..\\windows\\evil.pdf", "evil.pdf"),
        ("/etc/passwd", "passwd"),
        ("no extension", "no_extension"),
    ],
)
def test_safe_filename_keeps_unicode_and_extension(name, expected):
    assert safe_filename(name) == expected


def test_safe_filename_caps_length_in_bytes():
    name = safe_filename("文" * 200 + ".pdf")
    assert name.endswith(".pdf")
    assert len(name.encode()) <= 150
    name.encode().decode()  # still valid UTF-8


def test_long_unicode_name_can_be_saved(tmp_path: Path):
    stored = save_upload("文" * 200 + ".pdf", PDF, tmp_path)
    assert stored.path.exists()


@pytest.mark.parametrize(
    "data, message",
    [(b"", "is empty"), (b"x" * 2048, "limit is"), (b"hello, not a pdf", "not a PDF")],
)
def test_validate_upload_rejects_bad_files(data, message):
    with pytest.raises(UploadError, match=message):
        validate_upload("f.pdf", data, max_bytes=1024)


def test_validate_upload_accepts_header_after_leading_bytes():
    validate_upload("f.pdf", b"\n\n" + PDF, max_bytes=1024)


def test_store_uploads_skips_bad_and_duplicate_files(tmp_path: Path):
    stored, problems = store_uploads(
        [("a.pdf", PDF), ("copy of a.pdf", PDF), ("empty.pdf", b""), ("b.pdf", PDF + b"b")],
        tmp_path,
        max_bytes=1024,
    )
    assert [f.name for f in stored] == ["a.pdf", "b.pdf"]
    assert len(problems) == 2
    assert any("copy of a.pdf" in p and "same content" in p for p in problems)
    assert any("empty.pdf" in p for p in problems)
    assert not list(tmp_path.glob("*.part"))  # no leftover temp files
    assert len(list(tmp_path.iterdir())) == 2  # the duplicate was never written
