"""Logging: JSON lines for production, readable text for local runs, and request IDs.

Every log record carries the ID of the request (API call or UI question) it belongs
to, so all lines of one request can be found together, e.g. ``jq 'select(.request_id
== "...")'``. The ID lives in a ContextVar, which follows the code across threads
started with contextvars and across ``await``.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

# Incoming X-Request-ID values are echoed into logs and headers: accept only short,
# plain IDs so a client can't inject fake log lines or huge headers.
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Attributes every LogRecord has; anything else was passed with ``extra=`` and is
# written as its own JSON field.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "request_id",
    "color_message",  # uvicorn's copy of the message with terminal colour codes
}


def new_request_id(candidate: str | None = None) -> str:
    """``candidate`` if it is a safe ID (e.g. from a proxy), otherwise a new random one."""
    if candidate and _VALID_ID.match(candidate):
        return candidate
    return uuid.uuid4().hex


def current_request_id() -> str | None:
    return _request_id.get()


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Tag every log line inside the block with a request ID."""
    token = _request_id.set(new_request_id(request_id))
    try:
        yield _request_id.get() or ""
    finally:
        _request_id.reset(token)


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: easy to ship to any log system and to query."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None)
        if request_id:
            entry["request_id"] = request_id
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s [%(request_id)s] %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        if not getattr(record, "request_id", None):
            record.request_id = "-"
        return super().format(record)


_HANDLER_NAME = "ragbase"


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Send all logs to stderr in ``fmt`` ("json" or "text"). Safe to call twice."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(_RequestIdFilter())
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Uvicorn installs its own handlers; route its logs through ours instead, so
    # every line has the same format. (Request lines come from our middleware.)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
    logging.getLogger("uvicorn.access").disabled = True
    # Libraries that log every HTTP call at INFO would drown out our own lines.
    for noisy in ("httpx", "httpcore", "groq._base_client"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, root.level))
