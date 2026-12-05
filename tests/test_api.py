"""The REST API, end to end through FastAPI's TestClient.

Uses the real RagService, database (in-memory SQLite), vector store and pipeline,
with a fake embedder and a scripted fake LLM: no network, no model downloads.
"""

import itertools
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ragbase.api import app
from ragbase.config import Settings
from ragbase.db import create_db_engine, init_db
from ragbase.service import RagService
from ragbase.vector_store import VectorStore
from tests.helpers import HashEmbedder, answer_reply, fake_model, make_pdf

KEY = {"X-API-Key": "test-key"}
QUOTE = "Emperor penguins breed in Antarctica."


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        data_dir=tmp_path,
        rerank_enabled=False,
        query_rewrite_enabled=False,
        retriever_k=4,
        rerank_top_n=4,
        api_key=SecretStr("test-key"),
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_client(settings: Settings, llm) -> TestClient:
    service = RagService(
        settings,
        store=VectorStore(HashEmbedder()),
        sessions=init_db(create_db_engine("sqlite://")),
        llm=llm,
    )
    app.state.service = service
    return TestClient(app)


@pytest.fixture
def client(tmp_path: Path):
    # The fake LLM always cites passage [1] with a quote from the sample PDF.
    llm = fake_model(
        *itertools.repeat(
            answer_reply(
                "They breed in Antarctica [1].",
                citations=[{"source_id": 1, "file": "x", "page": 1, "quote": QUOTE}],
            ),
            50,
        )
    )
    with make_client(make_settings(tmp_path), llm) as client:
        yield client
    app.state.service = None


@pytest.fixture
def pdf_bytes(tmp_path: Path) -> bytes:
    path = make_pdf(tmp_path / "animals.pdf", [QUOTE, "Camels store fat in their humps."])
    return path.read_bytes()


def upload(client, pdf_bytes, name="animals.pdf"):
    return client.post(
        "/documents", headers=KEY, files=[("files", (name, pdf_bytes, "application/pdf"))]
    )


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] and body["vector_store"]


def test_writes_need_the_api_key(client, pdf_bytes):
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    assert (
        client.post("/ask", headers={"X-API-Key": "wrong"}, json={"question": "hi"}).status_code
        == 401
    )
    assert client.get("/admin/stats").status_code == 401
    assert client.get("/documents").status_code == 200  # reads are open


def test_writes_are_disabled_without_a_configured_key(tmp_path):
    with make_client(make_settings(tmp_path, api_key=None), fake_model()) as client:
        response = client.post("/ask", headers=KEY, json={"question": "hi"})
    app.state.service = None
    assert response.status_code == 503


def test_upload_and_list_documents(client, pdf_bytes):
    response = upload(client, pdf_bytes)
    assert response.status_code == 201
    [document] = response.json()["documents"]
    assert (document["filename"], document["pages"]) == ("animals.pdf", 2)
    assert client.get("/documents").json()[0]["id"] == document["id"]

    again = upload(client, pdf_bytes, name="copy.pdf")  # same content: no new document
    assert again.status_code == 201
    assert len(client.get("/documents").json()) == 1


def test_upload_rejects_non_pdfs(client):
    response = client.post(
        "/documents", headers=KEY, files=[("files", ("notes.pdf", b"plain text", "text/plain"))]
    )
    assert response.status_code == 422
    assert "not a PDF" in str(response.json())


def test_ask_before_upload_is_a_conflict(client):
    assert client.post("/ask", headers=KEY, json={"question": "hi"}).status_code == 409


def test_ask_returns_structured_answer_and_persists_the_conversation(client, pdf_bytes):
    upload(client, pdf_bytes)
    response = client.post("/ask", headers=KEY, json={"question": "Where do penguins breed?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]["answerable"] is True
    assert body["answer"]["citations"][0]["file"] == "animals.pdf"  # taken from the source
    assert body["sources"][0]["cited"] is True
    assert body["latency_ms"] >= 0

    follow_up = client.post(
        "/ask",
        headers=KEY,
        json={"question": "And camels?", "conversation_id": body["conversation_id"]},
    )
    assert follow_up.json()["conversation_id"] == body["conversation_id"]

    conversation = client.get(f"/conversations/{body['conversation_id']}").json()
    roles = [m["role"] for m in conversation["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert conversation["messages"][1]["details"]["confidence"] == "high"


def test_ask_validation_and_not_found(client, pdf_bytes):
    upload(client, pdf_bytes)
    assert client.post("/ask", headers=KEY, json={"question": ""}).status_code == 422
    missing_conversation = {"question": "q", "conversation_id": "nope"}
    assert client.post("/ask", headers=KEY, json=missing_conversation).status_code == 404
    missing_document = {"question": "q", "document_ids": [999]}
    assert client.post("/ask", headers=KEY, json=missing_document).status_code == 404
    assert client.get("/conversations/nope").status_code == 404


def test_llm_failure_is_a_502_with_a_friendly_message(tmp_path, pdf_bytes):
    class DownLLM(type(fake_model())):
        def _generate(self, *args, **kwargs):
            raise ConnectionError("refused")

    with make_client(make_settings(tmp_path), DownLLM(messages=iter([]))) as client:
        upload(client, pdf_bytes)
        response = client.post("/ask", headers=KEY, json={"question": "q"})
        stats = client.get("/admin/stats", headers=KEY).json()
    app.state.service = None
    assert response.status_code == 502
    assert "ollama serve" in response.json()["detail"]
    assert stats["total_questions"] == 0  # failed questions aren't stored


def test_feedback_and_stats(client, pdf_bytes):
    upload(client, pdf_bytes)
    answer = client.post("/ask", headers=KEY, json={"question": "Where?"}).json()

    up = {"message_id": answer["message_id"], "rating": "up"}
    assert client.post("/feedback", headers=KEY, json=up).status_code == 204
    bad = {"message_id": answer["message_id"], "rating": "maybe"}
    assert client.post("/feedback", headers=KEY, json=bad).status_code == 422
    missing = {"message_id": 999, "rating": "down"}
    assert client.post("/feedback", headers=KEY, json=missing).status_code == 404
    user_message = {"message_id": answer["message_id"] - 1, "rating": "up"}
    assert client.post("/feedback", headers=KEY, json=user_message).status_code == 422

    stats = client.get("/admin/stats", headers=KEY).json()
    assert stats["total_questions"] == 1
    assert stats["thumbs_up_rate"] == 1.0
    assert stats["top_documents"] == [{"filename": "animals.pdf", "questions": 1}]
    assert len(stats["questions_per_day"]) == 1


def test_request_ids_are_echoed_or_generated(client):
    assert (
        client.get("/health", headers={"X-Request-ID": "trace-42"}).headers["X-Request-ID"]
        == "trace-42"
    )
    generated = client.get("/health", headers={"X-Request-ID": "bad id!"}).headers["X-Request-ID"]
    assert generated != "bad id!" and len(generated) == 32


def test_upload_limits(tmp_path, pdf_bytes):
    settings = make_settings(tmp_path, max_upload_mb=0.01, max_upload_files=2)  # 10 KB
    with make_client(settings, fake_model()) as client:
        too_many = [("files", (f"{i}.pdf", pdf_bytes, "application/pdf")) for i in range(3)]
        many = client.post("/documents", headers=KEY, files=too_many)
        big = b"%PDF-" + b"0" * 20_000
        large = client.post(
            "/documents", headers=KEY, files=[("files", ("big.pdf", big, "application/pdf"))]
        )
        huge = client.post(
            "/documents",
            headers={**KEY, "Content-Length": str(10**9)},
            content=b"x",
        )
    app.state.service = None
    assert many.status_code == 413
    assert large.status_code == 422
    assert "larger than the 0.01 MB limit" in str(large.json())
    assert huge.status_code == 413
