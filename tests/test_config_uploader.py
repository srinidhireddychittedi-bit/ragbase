from pathlib import Path

from ragbase.config import LLMProvider, Settings
from ragbase.uploader import safe_filename, save_upload


def test_provider_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert Settings(_env_file=None).resolved_provider is LLMProvider.OLLAMA


def test_groq_key_selects_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    settings = Settings(_env_file=None)
    assert settings.resolved_provider is LLMProvider.GROQ
    assert settings.groq_api_key.get_secret_value() == "test-key"


def test_explicit_provider_wins(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("RAGBASE_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("RAGBASE_CHUNK_SIZE", "512")
    settings = Settings(_env_file=None)
    assert settings.resolved_provider is LLMProvider.OLLAMA
    assert settings.chunk_size == 512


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
