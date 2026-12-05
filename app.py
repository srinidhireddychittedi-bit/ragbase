"""RagBase Streamlit UI. Run with: streamlit run app.py"""

from __future__ import annotations

import random
from pathlib import Path

import streamlit as st

from ragbase.chain import QAChain, format_source
from ragbase.config import get_settings
from ragbase.model import describe_llm
from ragbase.pipeline import build_chain
from ragbase.uploader import save_upload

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

settings = get_settings()


@st.cache_resource(show_spinner=False, max_entries=8)
def load_chain(files: tuple[tuple[str, str], ...]) -> QAChain:
    """Build (and cache) a chain for a set of stored files.

    ``files`` holds ``(path, display_name)`` pairs. Paths are content-addressed,
    so re-uploading the same PDFs reuses the existing index.
    """
    return build_chain([(Path(path), name) for path, name in files], settings)


def reset_conversation() -> None:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, source in enumerate(sources, 1):
            st.markdown(f"**[{i}] {source['label']}**")
            st.caption(source["content"])


def sidebar() -> list:
    with st.sidebar:
        st.header("🐧 RagBase")
        st.caption("Private chat with your documents")
        uploaded = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        st.button("New conversation", on_click=reset_conversation, use_container_width=True)
        st.divider()
        st.caption(f"Model: {describe_llm(settings)}")
        st.caption(f"Embeddings: {settings.embedding_model}")
        if settings.rerank_enabled:
            st.caption(f"Reranker: {settings.reranker_model}")
    return uploaded or []


def main() -> None:
    st.set_page_config(page_title="RagBase", page_icon="🐧", layout="centered")

    if "messages" not in st.session_state:
        reset_conversation()

    uploaded = sidebar()
    if not uploaded:
        st.title("RagBase")
        st.subheader("Get answers from your documents")
        st.info("Upload one or more PDF files in the sidebar to get started.")
        st.stop()

    stored = [save_upload(f.name, f.getvalue(), settings.uploads_dir) for f in uploaded]
    key = tuple(sorted((str(s.path), s.name) for s in stored))
    try:
        with st.spinner(f"Analyzing {len(stored)} document(s)..."):
            chain = load_chain(key)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])
            render_sources(message.get("sources", []))

    limit = settings.conversation_messages_limit
    if limit > 0 and len(st.session_state.messages) >= limit:
        st.warning("You have reached the conversation limit. Start a new conversation.")
        st.stop()

    question = st.chat_input("Ask your question here")
    if not question:
        return

    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.status(random.choice(LOADING_MESSAGES), state="running") as status:
                answer = chain.stream(question, history=history[1:])
                status.update(label="Found relevant passages", state="complete")
            text = st.write_stream(answer.tokens)
        except Exception as error:  # surface LLM/connection problems in the UI
            st.error(f"Could not get an answer: {error}")
            st.session_state.messages.pop()
            st.stop()
        sources = [
            {"label": format_source(doc), "content": doc.page_content} for doc in answer.sources
        ]
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})


main()
