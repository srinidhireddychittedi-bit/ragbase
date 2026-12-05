"""The container health check, against a real local HTTP server."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ragbase import healthcheck


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/ok" else 503)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_is_healthy(server):
    assert healthcheck.is_healthy(f"{server}/ok")
    assert not healthcheck.is_healthy(f"{server}/down")  # 503
    assert not healthcheck.is_healthy("http://127.0.0.1:9/")  # nothing listening


def test_passes_if_either_default_endpoint_answers(server, monkeypatch):
    monkeypatch.delenv("RAGBASE_HEALTHCHECK_URL", raising=False)
    monkeypatch.setattr(healthcheck, "DEFAULT_URLS", ("http://127.0.0.1:9/", f"{server}/ok"))
    assert healthcheck.main() == 0
    monkeypatch.setattr(healthcheck, "DEFAULT_URLS", ("http://127.0.0.1:9/",))
    assert healthcheck.main() == 1


def test_configured_url_wins(server, monkeypatch):
    monkeypatch.setenv("RAGBASE_HEALTHCHECK_URL", f"{server}/down")
    monkeypatch.setattr(healthcheck, "DEFAULT_URLS", (f"{server}/ok",))
    assert healthcheck.main() == 1
