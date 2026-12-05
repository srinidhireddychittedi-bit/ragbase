"""Smoke tests for the Streamlit UI using Streamlit's AppTest (no browser, no LLM)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragbase.config import get_settings

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # don't pick up a developer's .env file
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_app_starts_with_upload_prompt():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "Upload one or more PDF files" in at.info[0].value


def test_bad_settings_show_message_not_traceback(monkeypatch):
    monkeypatch.setenv("RAGBASE_CHUNK_OVERLAP", "5000")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "misconfigured" in at.error[0].value
    assert "chunk_overlap" in at.error[0].value
