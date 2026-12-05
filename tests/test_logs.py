"""Logging: JSON format, request IDs, and how the API exposes them."""

import json
import logging

import pytest

from ragbase.logs import (
    JsonFormatter,
    configure_logging,
    current_request_id,
    new_request_id,
    request_context,
)


@pytest.fixture(autouse=True)
def restore_logging():
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def test_request_ids_accept_only_safe_values():
    assert new_request_id("abc-123_X.y") == "abc-123_X.y"
    for bad in ("", "has space", "line\nbreak", "x" * 65, None):
        generated = new_request_id(bad)
        assert generated != bad and len(generated) == 32


def test_request_context_is_scoped():
    assert current_request_id() is None
    with request_context("outer") as outer:
        assert outer == current_request_id() == "outer"
        with request_context() as inner:
            assert current_request_id() == inner != "outer"
        assert current_request_id() == "outer"
    assert current_request_id() is None


def test_json_lines_carry_request_id_extras_and_exceptions(capsys):
    configure_logging("INFO", "json")
    log = logging.getLogger("ragbase.test")
    with request_context("req-1"):
        log.info("answered in %d ms", 42, extra={"latency_ms": 42, "agent": False})
        try:
            raise ValueError("boom")
        except ValueError:
            log.exception("failed")
    log.debug("hidden")  # below the level
    first, second = (json.loads(line) for line in capsys.readouterr().err.splitlines())
    assert first["message"] == "answered in 42 ms"
    assert (first["request_id"], first["latency_ms"], first["agent"]) == ("req-1", 42, False)
    assert first["level"] == "INFO" and first["logger"] == "ragbase.test"
    assert "ValueError: boom" in second["exception"]


def test_configure_logging_twice_keeps_one_handler():
    configure_logging("INFO", "text")
    configure_logging("WARNING", "json")
    ours = [h for h in logging.getLogger().handlers if h.get_name() == "ragbase"]
    assert len(ours) == 1 and isinstance(ours[0].formatter, JsonFormatter)
    assert logging.getLogger().level == logging.WARNING


def test_text_format_without_request(capsys):
    configure_logging("INFO", "text")
    logging.getLogger("ragbase.test").info("hello")
    assert "[-] hello" in capsys.readouterr().err
