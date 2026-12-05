"""RagBase Streamlit UI. Run with: streamlit run app.py"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from ragbase.config import Settings, get_settings
from ragbase.errors import friendly_error
from ragbase.ingestor import DocumentError
from ragbase.model import describe_llm
from ragbase.pipeline import RagPipeline, build_pipeline, create_store
from ragbase.presentation import result_to_message
from ragbase.uploader import StoredFile, store_uploads
from ragbase.vector_store import VectorStore

LOADING_MESSAGES = [
    "Calculating your answer through multiverse...",
    "Adjusting quantum entanglement...",
    "Summoning star wisdom... almost there!",
    "Consulting Schrödinger's cat...",
    "Warping spacetime for your response...",
    "Balancing neutron star equations...",
    "Analyzing dark matter... please wait...",
    "Engaging hyperdrive... en route!",
    "Gathering photons from a galaxy...",
    "Beaming data from Andromeda... stand by!",
]
GREETING = "Hi! What do you want to know about your documents?"
AVATARS = {"assistant": "🐧", "user": "🧑"}

logger = logging.getLogger("ragbase.app")


@st.cache_resource(show_spinner=False)
def get_store(_settings: Settings) -> VectorStore:
    """One vector store per process: a Qdrant path can only be opened once."""
    return create_store(_settings)


@st.cache_resource(show_spinner=False, max_entries=8)
def load_pipeline(
    files: tuple[tuple[str, str, str], ...], _settings: Settings, _store: VectorStore
) -> RagPipeline:
    """Build (and cache) the QA chain and agent for a set of stored files.

    ``files`` holds ``(sha256, path, display_name)`` triples, so the cache key is
    the content of the documents. Arguments starting with an underscore are not
    hashed by Streamlit. Files already in the persistent index aren't re-embedded.
    """
    stored = [StoredFile(name=name, path=Path(path), sha256=sha) for sha, path, name in files]
    return build_pipeline(stored, _settings, _store)


def reset_conversation() -> None:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]


CONFIDENCE_BADGES = {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}


def render_message(message: dict) -> None:
    """Draw one chat message; assistant messages carry the structured answer fields."""
    if message.get("answerable") is False:
        st.info(message["content"], icon="🔍")
    else:
        st.markdown(message["content"])
    if "confidence" in message and message.get("answerable"):
        st.caption(f"Confidence: {CONFIDENCE_BADGES[message['confidence']]}")
    for warning in message.get("warnings", []):
        st.caption(f"⚠️ {warning}")
    sources = message.get("sources", [])
    if sources:
        cited = sum(s["cited"] for s in sources)
        with st.expander(f"Sources ({cited} cited of {len(sources)} retrieved)"):
            for source in sources:
                marker = "✅ " if source["cited"] else ""
                st.markdown(f"**{marker}[{source['id']}] {source['label']}**")
                if source["quote"]:
                    st.markdown(f"> {source['quote']}")
                st.caption(source["content"])
    tool_calls = message.get("tool_calls", [])
    if tool_calls:
        with st.expander(f"Tool calls ({len(tool_calls)})"):
            for i, call in enumerate(tool_calls, 1):
                args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                st.markdown(f"**{i}. `{call['name']}({args})`** · {call['duration_ms']:.0f} ms")
                st.caption(call["result_preview"])


def sidebar(settings: Settings) -> list:
    with st.sidebar:
        st.header("🐧 RagBase")
        st.caption("Private chat with your documents")
        uploaded = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        st.caption(f"Up to {settings.max_upload_mb:.0f} MB and {settings.max_pages} pages per file")
        st.toggle(
            "Agent mode",
            key="agent_mode",
            help="Let the model call tools (search, read a page, list or summarize "
            f"documents; up to {settings.agent_max_tool_calls} calls). Slower; needs a "
            "model that supports tool calling.",
        )
        st.button("New conversation", on_click=reset_conversation, width="stretch")
        st.divider()
        st.caption(f"Model: {describe_llm(settings)}")
        st.caption(f"Embeddings: {settings.embedding_model}")
        if settings.rerank_enabled:
            st.caption(f"Reranker: {settings.reranker_model}")
    return uploaded or []


def load_settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as error:
        problems = "\n".join(
            f"- `{'.'.join(map(str, e['loc'])) or 'settings'}`: {e['msg']}" for e in error.errors()
        )
        st.error(f"RagBase is misconfigured. Fix these settings in `.env`:\n\n{problems}")
        st.stop()


def main() -> None:
    st.set_page_config(page_title="RagBase", page_icon="🐧", layout="centered")
    settings = load_settings()

    if "messages" not in st.session_state:
        reset_conversation()

    uploaded = sidebar(settings)
    if not uploaded:
        st.title("RagBase")
        st.subheader("Get answers from your documents")
        st.info("Upload one or more PDF files in the sidebar to get started.")
        st.stop()

    stored, problems = store_uploads(
        ((f.name, f.getvalue()) for f in uploaded), settings.uploads_dir, settings.max_upload_bytes
    )
    for problem in problems:
        st.warning(problem)
    if not stored:
        st.stop()

    key = tuple(sorted((s.sha256, str(s.path), s.name) for s in stored))
    # A new set of documents starts a new conversation: old answers and their
    # citations refer to documents that are no longer loaded.
    if st.session_state.get("documents_key") != key:
        st.session_state.documents_key = key
        reset_conversation()

    try:
        with st.spinner(f"Analyzing {len(stored)} document(s)..."):
            pipeline = load_pipeline(key, settings, get_store(settings))
    except DocumentError as error:
        st.error(str(error))
        st.stop()
    except Exception:
        logger.exception("Failed to index documents")
        st.error(
            "Could not index the documents. The embedding or reranking model may have "
            "failed to download; check your internet connection and try again."
        )
        st.stop()
    ingest = pipeline.ingest
    if ingest.reused_files:
        st.caption(
            f"Reused the existing index for {len(ingest.reused_files)} file(s); "
            f"embedded {len(ingest.new_files)} new file(s)."
        )
    if ingest.files_without_text:
        names = ", ".join(ingest.files_without_text)
        st.warning(f"No text found in {names} (scanned PDFs need OCR). They were skipped.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            render_message(message)

    limit = settings.conversation_messages_limit
    if limit > 0 and len(st.session_state.messages) >= limit:
        st.warning("You have reached the conversation limit. Start a new conversation.")
        st.stop()

    question = (st.chat_input("Ask your question here") or "").strip()
    if not question:
        return

    history = list(st.session_state.messages[1:])  # without the greeting
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        agent_mode = st.session_state.get("agent_mode", False)
        try:
            with st.status(random.choice(LOADING_MESSAGES), state="running") as status:
                if agent_mode:
                    result = pipeline.agent.ask(question, history=history)
                    label = f"Made {len(result.tool_calls)} tool call(s)"
                else:
                    result = pipeline.qa.ask(question, history=history)
                    label = f"Found {len(result.sources)} relevant passage(s)"
                    if result.search_query != question:
                        label += f" for “{result.search_query}”"
                status.update(label=label, state="complete")
        except Exception as error:
            logger.exception("Failed to answer question")
            st.error(friendly_error(error, settings))
            st.session_state.messages.pop()  # let the user ask again
            st.stop()
        message = result_to_message(result)
        render_message(message)

    st.session_state.messages.append(message)


main()
