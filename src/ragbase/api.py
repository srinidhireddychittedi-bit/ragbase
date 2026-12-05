"""REST API over the same RagService the Streamlit app uses.

Run with:  uvicorn ragbase.api:app --port 8000      (docs at /docs)

Endpoints that write data or reveal usage (uploads, questions, feedback, stats)
need the ``X-API-Key`` header to match ``RAGBASE_API_KEY``. If no key is configured
they are disabled (503): failing closed beats accidentally running an open API.

Every response carries an ``X-Request-ID`` header (the client's, if it sent a valid
one), and every log line written while handling the request includes that ID.
"""

from __future__ import annotations

import logging
import secrets
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import text

from ragbase import __version__
from ragbase import repository as repo
from ragbase.config import Settings, get_settings
from ragbase.errors import friendly_error
from ragbase.ingestor import DocumentError
from ragbase.logs import configure_logging, request_context
from ragbase.schemas import Answer
from ragbase.service import NotFoundError, RagService

logger = logging.getLogger(__name__)

# Starlette renamed the 413 and 422 constants between versions; literals avoid
# depending on either name.
TOO_LARGE = 413
UNPROCESSABLE = 422


# --- request / response models -------------------------------------------------------


class DocumentOut(BaseModel):
    id: int
    filename: str
    pages: int
    uploaded_at: datetime


class UploadResponse(BaseModel):
    documents: list[DocumentOut]
    problems: list[str] = Field(description="Files that were rejected or skipped, and why.")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(
        default=None, description="Continue a conversation; omit to start a new one."
    )
    document_ids: list[int] | None = Field(
        default=None, min_length=1, description="Limit the search; omit to use all documents."
    )
    agent: bool = Field(default=False, description="Use the tool-calling agent.")


class SourceOut(BaseModel):
    id: int
    label: str
    content: str
    cited: bool
    quote: str | None


class ToolCallOut(BaseModel):
    name: str
    args: dict[str, Any]
    result_preview: str
    duration_ms: float


class AskResponse(BaseModel):
    conversation_id: str
    message_id: int
    answer: Answer
    sources: list[SourceOut]
    search_query: str
    warnings: list[str]
    tool_calls: list[ToolCallOut]
    latency_ms: float


class MessageOut(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    rating: int | None = None
    details: dict[str, Any] | None = Field(
        default=None, description="Structured answer data for assistant messages."
    )


class ConversationOut(BaseModel):
    id: str
    messages: list[MessageOut]


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


class DayCount(BaseModel):
    day: date
    questions: int


class DocumentCount(BaseModel):
    filename: str
    questions: int


class StatsOut(BaseModel):
    total_questions: int
    questions_per_day: list[DayCount]
    avg_latency_ms: float | None
    feedback_count: int
    thumbs_up_rate: float | None
    top_documents: list[DocumentCount]


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: bool
    vector_store: bool


# --- dependencies ----------------------------------------------------------------------


def get_service() -> RagService:
    # Replaced in tests via app.dependency_overrides.
    return app.state.service


def get_api_settings() -> Settings:
    return get_service().settings


def require_api_key(
    settings: Annotated[Settings, Depends(get_api_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    if settings.api_key is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Write endpoints are disabled: set RAGBASE_API_KEY to enable them.",
        )
    # compare_digest takes the same time whether the first or last character differs.
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode(), settings.api_key.get_secret_value().encode()
    ):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key header.")


Service = Annotated[RagService, Depends(get_service)]
WriteAccess = Depends(require_api_key)


# --- app -------------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests set app.state.service themselves; otherwise build the real service once.
    if getattr(app.state, "service", None) is None:
        settings = get_settings()
        configure_logging(settings.log_level, settings.log_format)
        app.state.service = RagService(settings)
    yield


app = FastAPI(
    title="RagBase API",
    version=__version__,
    description="Ask questions about your PDFs and get structured, cited answers.",
    lifespan=lifespan,
)


_MULTIPART_OVERHEAD = 1024 * 1024


@app.middleware("http")
async def request_id_and_logging(request: Request, call_next):
    """Assign a request ID, reject oversized uploads early, and log one line per request."""
    with request_context(request.headers.get("x-request-id")) as request_id:
        start = time.perf_counter()
        response = _reject_oversized_upload(request)
        if response is None:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s %d",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )
        return response


def _reject_oversized_upload(request: Request) -> JSONResponse | None:
    """Refuse an upload from its Content-Length header, before the body is read.

    The per-file limit is enforced again in the endpoint, which also covers requests
    without a Content-Length header.
    """
    if request.method != "POST" or request.url.path != "/documents":
        return None
    settings = get_service().settings
    limit = settings.max_upload_files * settings.max_upload_bytes + _MULTIPART_OVERHEAD
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError:
        return None
    if length <= limit:
        return None
    return JSONResponse(
        {
            "detail": f"Upload too large: at most {settings.max_upload_files} files of "
            f"{settings.max_upload_mb:g} MB each."
        },
        status_code=TOO_LARGE,
    )


@app.get("/health", response_model=HealthOut, tags=["meta"])
def health(service: Service) -> HealthOut:
    try:
        with service.session() as session:
            session.execute(text("SELECT 1"))
        database = True
    except Exception:
        logger.exception("Database health check failed")
        database = False
    try:
        service.store.count()
        vector_store = True
    except Exception:
        logger.exception("Vector store health check failed")
        vector_store = False
    ok = database and vector_store
    return HealthOut(
        status="ok" if ok else "degraded",
        version=__version__,
        database=database,
        vector_store=vector_store,
    )


@app.get("/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents(service: Service) -> list[DocumentOut]:
    with service.session() as session:
        return [
            DocumentOut.model_validate(r, from_attributes=True)
            for r in repo.list_documents(session)
        ]


@app.post(
    "/documents",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[WriteAccess],
    tags=["documents"],
)
def upload_documents(
    service: Service, files: Annotated[list[UploadFile], File(description="PDF files")]
) -> UploadResponse:
    limits = service.settings
    if len(files) > limits.max_upload_files:
        raise HTTPException(
            TOO_LARGE,
            f"Too many files: at most {limits.max_upload_files} per request.",
        )
    uploads, oversized = [], []
    for f in files:
        name = f.filename or "document.pdf"
        # Read at most one byte past the limit: enough to know a file is too large
        # without loading all of it into memory.
        data = f.file.read(limits.max_upload_bytes + 1)
        if len(data) > limits.max_upload_bytes:
            oversized.append(f"'{name}' is larger than the {limits.max_upload_mb:g} MB limit.")
        else:
            uploads.append((name, data))
    stored, problems = service.save_uploads(uploads)
    problems = oversized + problems
    if not stored:
        raise HTTPException(UNPROCESSABLE, {"problems": problems})
    try:
        pipeline = service.load(stored)
    except DocumentError as error:
        raise HTTPException(UNPROCESSABLE, str(error)) from error
    problems += [
        f"No text found in '{name}' (scanned PDFs need OCR); skipped."
        for name in pipeline.ingest.files_without_text
    ]
    with service.session() as session:
        rows = [repo.get_document_by_hash(session, f.sha256) for f in stored]
        documents = [
            DocumentOut.model_validate(r, from_attributes=True) for r in rows if r is not None
        ]
    return UploadResponse(documents=documents, problems=problems)


@app.post("/ask", response_model=AskResponse, dependencies=[WriteAccess], tags=["questions"])
def ask(request: AskRequest, service: Service) -> AskResponse:
    try:
        files = service.files_for(request.document_ids)
    except NotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    if not files:
        raise HTTPException(status.HTTP_409_CONFLICT, "Upload documents before asking questions.")
    try:
        outcome = service.ask(request.question, files, request.conversation_id, agent=request.agent)
    except NotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    except DocumentError as error:
        raise HTTPException(UNPROCESSABLE, str(error)) from error
    except Exception as error:
        # LLM / network failures: the upstream dependency failed, not this request.
        logger.exception("Failed to answer question")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, friendly_error(error, service.settings)
        ) from error
    message = outcome.message
    return AskResponse(
        conversation_id=outcome.conversation_id,
        message_id=outcome.message_id,
        answer=Answer(
            answer=message["content"],
            citations=message["citations"],
            confidence=message["confidence"],
            answerable=message["answerable"],
        ),
        sources=message["sources"],
        search_query=message["search_query"],
        warnings=message["warnings"],
        tool_calls=message["tool_calls"],
        latency_ms=outcome.latency_ms,
    )


@app.get("/conversations/{conversation_id}", response_model=ConversationOut, tags=["questions"])
def get_conversation(conversation_id: str, service: Service) -> ConversationOut:
    try:
        messages = service.conversation(conversation_id)
    except NotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    return ConversationOut(
        id=conversation_id,
        messages=[
            MessageOut(
                id=m["id"],
                role=m["role"],
                content=m["content"],
                created_at=m["created_at"],
                rating=m["rating"],
                details=m["payload"],
            )
            for m in messages
        ],
    )


@app.post(
    "/feedback",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[WriteAccess],
    tags=["questions"],
)
def feedback(request: FeedbackRequest, service: Service) -> None:
    try:
        service.feedback(request.message_id, 1 if request.rating == "up" else -1, request.comment)
    except NotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    except ValueError as error:
        raise HTTPException(UNPROCESSABLE, str(error)) from error


@app.get("/admin/stats", response_model=StatsOut, dependencies=[WriteAccess], tags=["admin"])
def admin_stats(service: Service) -> StatsOut:
    stats = service.stats()
    return StatsOut(
        total_questions=stats.total_questions,
        questions_per_day=[DayCount(day=d, questions=n) for d, n in stats.questions_per_day],
        avg_latency_ms=stats.avg_latency_ms,
        feedback_count=stats.feedback_count,
        thumbs_up_rate=stats.thumbs_up_rate,
        top_documents=[
            DocumentCount(filename=name, questions=n) for name, n in stats.top_documents
        ],
    )
