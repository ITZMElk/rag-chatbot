"""Streamlit UI for the domain-specific RAG chatbot.

The user experience is intentionally simple: upload PDFs, ingest them into a
local vector store, ask questions in chat, and inspect the retrieved sources
used to build the response.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import html
import logging
import re
import time
from textwrap import dedent
from uuid import uuid4
from pathlib import Path

import streamlit as st

from generator import generate_answer, generate_suggested_questions
from ingest import get_collection, get_indexed_documents, ingest_uploaded_pdfs
from retriever import retrieve_context


st.set_page_config(page_title="Domain Knowledge Assistant", page_icon="🤖", layout="wide")

logger = logging.getLogger(__name__)
FALLBACK_SUGGESTED_QUESTIONS = [
    "Summarize the key ideas in my documents.",
    "What are the main topics covered?",
    "What should I know first?",
]
DOCUMENT_TAG_COLORS = ("#6366F1", "#14B8A6", "#F59E0B")


def _similarity_color(similarity: object) -> str:
    try:
        value = float(similarity or 0)
    except (TypeError, ValueError):
        return "#ef4444"
    if value >= 0.7:
        return "#22c55e"
    if value >= 0.4:
        return "#f59e0b"
    return "#ef4444"


def _clean_filename(filename: str) -> str:
    path = Path(filename)
    stem = re.sub(
        r"(?:[\s_-]+\d{8,}(?:[\s_-]+\d{1,4})*|(?:[\s_-]+\d{1,4}){5,})$",
        "",
        path.stem,
    )
    stem = stem.replace("_", " ").replace("-", " ").strip()
    return f"{stem}{path.suffix.lower()}"


def _get_average_similarity(messages: list[dict[str, object]]) -> float | None:
    values: list[float] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for source in message.get("sources") or []:
            try:
                values.append(float(source.get("similarity", 0) or 0))
            except (TypeError, ValueError):
                continue
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def _get_last_response_time(messages: list[dict[str, object]]) -> int | None:
    for message in reversed(messages):
        if message.get("role") == "assistant" and message.get("response_time_ms") is not None:
            return int(message["response_time_ms"])
    return None


def _render_stat_card(icon: str, title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-icon">{html.escape(icon)}</div>
            <div class="stat-title">{html.escape(title)}</div>
            <div class="stat-value">{html.escape(value)}</div>
            <div class="stat-meta">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_document_cards(collection_name: str) -> list[dict[str, object]]:
    collection = get_collection(collection_name)
    result = collection.get(include=["metadatas"])
    metadatas = result.get("metadatas") or []
    rows: dict[str, dict[str, object]] = {}

    for metadata in metadatas:
        if isinstance(metadata, list):
            items = metadata
        elif isinstance(metadata, dict):
            items = [metadata]
        else:
            continue

        for item in items:
            if not isinstance(item, dict):
                continue
            source = item.get("source")
            if not source:
                continue
            entry = rows.setdefault(
                str(source),
                {"filename": str(source), "pages": set(), "chunks": 0, "status": "Indexed"},
            )
            if item.get("page") is not None:
                entry["pages"].add(item["page"])
            entry["chunks"] = int(entry.get("chunks", 0)) + 1

    cards = []
    for source, entry in rows.items():
        pages = entry["pages"]
        cards.append(
            {
                "filename": source,
                "pages": len(pages),
                "chunks": int(entry.get("chunks", 0)),
                "status": entry.get("status", "Indexed"),
            }
        )
    cards.sort(key=lambda item: str(item["filename"]))
    return cards


def _get_document_chunks(
    collection_name: str,
    source_name: str,
    limit: int = 3,
) -> list[dict[str, object]]:
    collection = get_collection(collection_name)
    result = collection.get(
        where={"source": source_name},
        include=["documents", "metadatas"],
    )
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    records = [
        (document, metadata)
        for document, metadata in zip(documents, metadatas)
        if isinstance(metadata, dict)
    ]
    records.sort(
        key=lambda record: (
            int(record[1].get("page", 0) or 0),
            int(record[1].get("chunk_index", 0) or 0),
        )
    )
    return [
        {
            "source": source_name,
            "page": metadata.get("page", "unknown"),
            "content": document,
        }
        for document, metadata in records[:limit]
    ]


def _get_newest_document(collection_name: str) -> str | None:
    result = get_collection(collection_name).get(include=["metadatas"])
    metadatas = result.get("metadatas") or []
    newest_source = None
    newest_timestamp = float("-inf")
    for metadata in metadatas:
        if (
            not isinstance(metadata, dict)
            or not metadata.get("source")
            or metadata.get("indexed_at") is None
        ):
            continue
        try:
            indexed_at = float(metadata["indexed_at"])
        except (TypeError, ValueError):
            continue
        if indexed_at > newest_timestamp:
            newest_source = str(metadata["source"])
            newest_timestamp = indexed_at
    return newest_source


def _render_sources(sources: list[dict[str, object]]) -> None:
    if not sources:
        return

    top_similarity = float(sources[0].get("similarity", 0) or 0)
    color = html.escape(_similarity_color(top_similarity), quote=True)
    confidence = html.escape(f"Confidence: {top_similarity:.1%}")
    st.markdown(
        f'<span style="display:inline-block;padding:0.25rem 0.65rem;'
        f'border-radius:999px;background:{color}22;color:{color};'
        f'font-weight:600">{confidence}</span>',
        unsafe_allow_html=True,
    )

    primary = sources[0]
    primary_name = str(primary.get("source", "unknown"))
    primary_page = str(primary.get("page", "unknown"))
    primary_chunk = str(primary.get("chunk_index", "unknown"))
    st.caption(
        f"{primary_name} · Page {primary_page} · Chunk {primary_chunk}"
    )
    primary_quote = html.escape(str(primary.get("content", "")))
    st.markdown(
        f'<blockquote class="source-quote">{primary_quote}</blockquote>',
        unsafe_allow_html=True,
    )

    with st.expander("Sources"):
        for source in sources:
            similarity = float(source.get("similarity", 0) or 0)
            source_name = str(source.get("source", "unknown"))
            page = str(source.get("page", "unknown"))
            chunk_index = str(source.get("chunk_index", "unknown"))
            st.text(
                f"{source_name} · Page {page} · Chunk {chunk_index}"
            )
            st.caption(f"Similarity: {similarity:.3f}")
            quote = html.escape(str(source.get("content", "")))
            st.markdown(
                f'<blockquote class="source-quote source-quote-compact">'
                f"{quote}</blockquote>",
                unsafe_allow_html=True,
            )


def _render_chat_message(role: str, content: object) -> None:
    role_class = "user" if role == "user" else "assistant"
    safe_role = html.escape(role_class, quote=True)
    safe_content = html.escape(str(content))
    st.markdown(
        f'<div class="chat-row {safe_role}">'
        f'<div class="message-pill {safe_role}">{safe_content}</div></div>',
        unsafe_allow_html=True,
    )


def inject_styles() -> None:
    st.markdown(
        dedent(
            """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    :root {
        --bg: #09090b;
        --surface: #111114;
        --surface-2: #17171c;
        --border: rgba(255, 255, 255, 0.08);
        --text: #f5f5f6;
        --muted: #8d94a3;
        --accent: #6366f1;
        --accent-soft: rgba(99, 102, 241, 0.16);
    }
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background: var(--bg);
        color: var(--text);
    }
    .stApp {
        background: var(--bg);
        color: var(--text);
    }
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .stSidebar {
        background: var(--bg);
        border-right: 1px solid var(--border);
        padding-top: 0.8rem;
    }
    .st-emotion-cache-1y4p8pa {
        background: var(--bg);
    }
    .page-header {
        margin-bottom: 1.2rem;
        padding-top: 0.2rem;
    }
    .page-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: var(--text);
        letter-spacing: -0.01em;
    }
    .page-subtitle {
        margin-top: 0.2rem;
        font-size: 0.93rem;
        color: var(--muted);
        line-height: 1.5;
    }
    .sidebar-block {
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.8rem 0.9rem;
        margin-bottom: 0.8rem;
        background: var(--surface);
    }
    .sidebar-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.2rem;
    }
    .sidebar-copy {
        font-size: 0.86rem;
        color: var(--muted);
        line-height: 1.55;
    }
    .sidebar-section-title {
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 0.55rem;
    }
    .doc-item {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.4rem 0;
        color: var(--text);
        font-size: 0.92rem;
    }
    .doc-item .doc-check {
        color: var(--accent);
        flex-shrink: 0;
    }
    .empty-state {
        min-height: 320px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 2rem;
        color: var(--muted);
        text-align: center;
        background: var(--surface);
    }
    .empty-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.35rem;
    }
    .empty-copy {
        font-size: 0.92rem;
        line-height: 1.6;
        max-width: 520px;
    }
    .message-stack {
        display: flex;
        flex-direction: column;
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .message-row {
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        max-width: 860px;
    }
    .message-row.user {
        margin-left: auto;
        justify-content: flex-end;
    }
    .message-row.assistant {
        margin-right: auto;
    }
    .message-avatar {
        width: 1.8rem;
        height: 1.8rem;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.9rem;
        flex-shrink: 0;
        border: 1px solid var(--border);
        background: var(--surface-2);
        color: var(--text);
    }
    .message-bubble {
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.8rem 0.95rem;
        line-height: 1.7;
        font-size: 0.95rem;
        color: var(--text);
        background: transparent;
    }
    .message-row.user .message-bubble {
        background: var(--surface-2);
        border-color: rgba(99, 102, 241, 0.18);
    }
    .message-meta {
        color: var(--muted);
        font-size: 0.76rem;
        margin: 0 0 0.35rem 0;
    }
    .typing-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.55rem 0.7rem;
        border-radius: 999px;
        background: var(--surface-2);
        border: 1px solid var(--border);
        color: var(--muted);
        font-size: 0.92rem;
        margin-bottom: 0.4rem;
    }
    .typing-dots {
        display: inline-flex;
        gap: 0.25rem;
    }
    .typing-dots span {
        width: 0.36rem;
        height: 0.36rem;
        border-radius: 50%;
        background: var(--accent);
        animation: blink 1.1s infinite ease-in-out;
    }
    .typing-dots span:nth-child(2) { animation-delay: 0.15s; }
    .typing-dots span:nth-child(3) { animation-delay: 0.3s; }
    @keyframes blink {
        0%, 80%, 100% { transform: scale(0.8); opacity: 0.45; }
        40% { transform: scale(1); opacity: 1; }
    }
    .source-group {
        margin-top: 0.5rem;
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
    }
    .source-item {
        padding: 0.55rem 0.65rem;
        border-radius: 10px;
        background: var(--surface-2);
        border: 1px solid var(--border);
    }
    .source-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        font-size: 0.84rem;
        color: var(--text);
    }
    .source-meta {
        color: var(--muted);
        font-size: 0.8rem;
    }
    .source-preview {
        margin-top: 0.3rem;
        font-size: 0.82rem;
        line-height: 1.5;
        color: var(--muted);
    }
    .confidence-block {
        margin-top: 0.5rem;
        padding: 0.55rem 0.65rem;
        border-radius: 10px;
        background: var(--surface-2);
        border: 1px solid var(--border);
    }
    .confidence-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-top: 0.1rem;
    }
    .confidence-label {
        color: var(--muted);
        font-size: 0.8rem;
        min-width: 72px;
    }
    .confidence-bar {
        flex: 1;
        height: 0.28rem;
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        overflow: hidden;
    }
    .confidence-fill {
        height: 100%;
        border-radius: inherit;
    }
    .confidence-value {
        color: var(--text);
        font-size: 0.8rem;
        font-weight: 600;
    }
    .chat-input-shell {
        position: sticky;
        bottom: 0;
        background: var(--bg);
        padding-top: 0.6rem;
        z-index: 5;
    }
    .stChatInput > div {
        border: 1px solid var(--border) !important;
        border-radius: 999px !important;
        background: var(--surface) !important;
        box-shadow: none !important;
    }
    .stButton > button {
        border-radius: 999px;
        border: 1px solid var(--border);
        background: var(--accent);
        color: white;
    }
    .stButton > button:hover {
        opacity: 0.95;
    }
    .stFileUploader > div {
        border: 1px dashed rgba(99, 102, 241, 0.32) !important;
        border-radius: 14px !important;
        background: transparent !important;
    }
    :root {
        --bg: #0C0E12;
        --surface: #13161D;
        --surface-2: #181C25;
        --text: #ECEEF2;
        --muted: #8A93A2;
        --hairline: #222733;
        --border: #222733;
        --accent: #6366F1;
        --accent-soft: rgba(99, 102, 241, 0.12);
        --indigo: #6366F1;
        --teal: #14B8A6;
        --amber: #F59E0B;
    }
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        max-width: 100%;
        overflow-x: hidden;
        background: var(--bg);
        color: var(--text);
    }
    [data-testid="stSidebar"] {
        background: var(--bg);
        border-right: 1px solid var(--hairline);
    }
    [data-testid="stAppViewContainer"] .main {
        position: relative;
        isolation: isolate;
    }
    [data-testid="stAppViewContainer"] .main::before {
        content: "";
        position: absolute;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background-image:
            radial-gradient(circle, rgba(138, 147, 162, 0.2) 1px, transparent 1.3px),
            linear-gradient(rgba(34, 39, 51, 0.22) 1px, transparent 1px),
            linear-gradient(90deg, rgba(34, 39, 51, 0.22) 1px, transparent 1px);
        background-size: 24px 24px, 96px 96px, 96px 96px;
        -webkit-mask-image: radial-gradient(ellipse at 50% 20%, #000 0%, transparent 78%);
        mask-image: radial-gradient(ellipse at 50% 20%, #000 0%, transparent 78%);
        opacity: 0.32;
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        position: relative;
        z-index: 1;
        width: 100%;
        max-width: 1120px;
        box-sizing: border-box;
        padding: 1.25rem clamp(0.9rem, 3vw, 2rem) 2rem;
    }
    .page-subtitle {
        margin-top: -0.65rem;
        margin-bottom: 1rem;
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .sidebar-section-title {
        color: var(--muted);
        letter-spacing: 0.08em;
    }
    .document-color-indicator {
        display: inline-block;
        width: 0.45rem;
        height: 0.45rem;
        border-radius: 50%;
        vertical-align: middle;
    }
    [data-testid="stCheckbox"] label {
        color: var(--text);
        overflow-wrap: anywhere;
    }
    .stButton > button {
        width: 100%;
        min-width: 0;
        min-height: 2rem;
        padding: 0.3rem 0.65rem;
        border: 1px solid var(--hairline) !important;
        border-radius: 999px;
        background: transparent !important;
        color: var(--text) !important;
        white-space: normal;
        overflow-wrap: anywhere;
        box-shadow: none !important;
    }
    .stButton > button:hover {
        border-color: var(--indigo) !important;
        background: rgba(99, 102, 241, 0.08) !important;
    }
    .stButton > button:focus-visible {
        outline: 2px solid var(--indigo);
        outline-offset: 2px;
    }
    .chat-row {
        display: flex;
        width: 100%;
        min-width: 0;
        margin: 0.45rem 0;
    }
    .chat-row.user {
        justify-content: flex-end;
    }
    .chat-row.assistant {
        justify-content: flex-start;
    }
    .message-pill {
        max-width: min(82%, 760px);
        min-width: 0;
        padding: 0.55rem 0.85rem;
        border: 1px solid var(--hairline);
        color: var(--text);
        line-height: 1.6;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .message-pill.user {
        border-color: rgba(99, 102, 241, 0.38);
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.12);
    }
    .message-pill.assistant {
        border-radius: 16px;
        background: rgba(19, 22, 29, 0.92);
    }
    .source-quote {
        max-width: 100%;
        box-sizing: border-box;
        margin: 0.45rem 0 0.85rem;
        padding: 0.75rem 0.9rem;
        border: 1px solid rgba(245, 158, 11, 0.22);
        border-left: 2px solid var(--amber);
        border-radius: 0 12px 12px 0;
        background: rgba(245, 158, 11, 0.07);
        color: var(--text);
        line-height: 1.6;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .source-quote-compact {
        margin-top: 0.35rem;
        font-size: 0.9rem;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--hairline);
        border-radius: 12px;
        background: rgba(19, 22, 29, 0.72);
    }
    .empty-state {
        min-height: 300px;
        border-color: var(--hairline);
        background: rgba(19, 22, 29, 0.72);
    }
    .empty-title {
        color: var(--text);
    }
    .empty-copy {
        color: var(--muted);
    }
    .stChatInput > div {
        border-color: var(--hairline) !important;
        background: var(--surface) !important;
    }
    @media (max-width: 640px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding: 1rem 0.8rem 1.5rem;
        }
        .message-pill {
            max-width: 94%;
        }
        .source-quote {
            padding: 0.65rem 0.75rem;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
            """
        ),
        unsafe_allow_html=True,
    )


inject_styles()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_collection_name" not in st.session_state:
    st.session_state.rag_collection_name = f"session_{uuid4()}"
if "rag_processed_uploads" not in st.session_state:
    st.session_state.rag_processed_uploads = set()
collection_name = st.session_state.rag_collection_name
collection = get_collection(collection_name)
has_documents = collection.count() > 0

if "rag_document_order" not in st.session_state:
    st.session_state.rag_document_order = get_indexed_documents(collection_name)
if "rag_latest_document" not in st.session_state:
    document_order = st.session_state.rag_document_order
    st.session_state.rag_latest_document = (
        _get_newest_document(collection_name)
        or (document_order[-1] if document_order else None)
    )
if "rag_suggested_questions_for" not in st.session_state:
    st.session_state.rag_suggested_questions_for = None
if "rag_suggested_questions" not in st.session_state:
    st.session_state.rag_suggested_questions = []

st.title("Domain Knowledge Assistant")
st.markdown(
    '<div class="page-subtitle">Grounded answers from your uploaded documents.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.divider()
    st.caption("Documents are private to this session.")
    if has_documents:
        uploaded_files = st.file_uploader(
            "Add PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_pdf_uploader",
        )
    else:
        uploaded_files = None
        st.caption("Upload PDFs from the main area to get started.")

    st.divider()
    st.markdown("<div class='sidebar-section-title'>Library</div>", unsafe_allow_html=True)
    documents = _get_document_cards(collection_name)
    selected_sources: list[str] = []
    if documents:
        for document_index, document in enumerate(documents):
            filename = str(document["filename"])
            tag_color = html.escape(
                DOCUMENT_TAG_COLORS[document_index % len(DOCUMENT_TAG_COLORS)],
                quote=True,
            )
            indicator_column, include_column, delete_column = st.columns(
                [0.06, 0.74, 0.20]
            )
            indicator_column.markdown(
                '<span class="document-color-indicator" '
                f'style="background-color:{tag_color}"></span>',
                unsafe_allow_html=True,
            )
            included = include_column.checkbox(
                _clean_filename(filename),
                value=True,
                key=f"include_{collection_name}_{filename}",
            )
            include_column.caption(
                f"{document['pages']} pages · {document['chunks']} chunks"
            )
            if included:
                selected_sources.append(filename)
            if delete_column.button(
                "🗑",
                key=f"delete_{collection_name}_{filename}",
                help="Delete document",
                type="secondary",
            ):
                collection.delete(where={"source": filename})
                document_order = st.session_state.rag_document_order
                if filename in document_order:
                    document_order.remove(filename)
                if st.session_state.rag_latest_document == filename:
                    st.session_state.rag_latest_document = (
                        _get_newest_document(collection_name)
                        or (document_order[-1] if document_order else None)
                    )
                    st.session_state.rag_suggested_questions_for = None
                st.rerun()
    else:
        st.caption("No documents have been indexed yet.")

    if st.session_state.messages and st.button(
        "Clear chat", use_container_width=True, key="clear_chat"
    ):
        st.session_state.messages = []
        st.rerun()

if not has_documents:
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="main_pdf_uploader",
    )

if uploaded_files:
    upload_entries = [
        (
            uploaded.name,
            uploaded.getvalue(),
            hashlib.sha256(uploaded.getvalue()).hexdigest(),
        )
        for uploaded in uploaded_files
    ]
    processed_uploads: set[str] = st.session_state.rag_processed_uploads
    new_uploads = [
        (name, content)
        for name, content, fingerprint in upload_entries
        if f"{name}:{fingerprint}" not in processed_uploads
    ]
    if new_uploads:
        with st.status("Indexing uploaded PDFs...", expanded=True) as status:
            st.write("Extracting pages, creating chunks, and saving them to this session.")
            result = ingest_uploaded_pdfs(new_uploads, collection_name)
            processed_uploads.update(
                f"{name}:{fingerprint}" for name, _, fingerprint in upload_entries
            )
            if result["ingested"]:
                document_order = st.session_state.rag_document_order
                for source_name in result["ingested"]:
                    if source_name in document_order:
                        document_order.remove(source_name)
                    document_order.append(source_name)
                st.session_state.rag_latest_document = document_order[-1]
                st.session_state.rag_suggested_questions_for = None
                status.update(
                    label=(
                        f"Indexed {len(result['ingested'])} document(s) · "
                        f"{result['chunk_count']} chunks"
                    ),
                    state="complete",
                )
            else:
                status.update(label="No new documents were indexed.", state="complete")
        st.rerun()
else:
    st.session_state.rag_processed_uploads = set()

has_documents = collection.count() > 0

if not st.session_state.messages:
    document_count = len(get_indexed_documents(collection_name))
    if has_documents:
        st.info(
            f"📄 {document_count} document"
            f"{'s' if document_count != 1 else ''} indexed — ask a question below"
        )
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div>
                    <div class="empty-title">Start by uploading a PDF.</div>
                    <div class="empty-copy">Ask a question in natural language and receive a grounded answer with source references.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

for message in st.session_state.messages:
    role = message.get("role", "assistant")
    is_user = role == "user"
    with st.container():
        _render_chat_message(
            "user" if is_user else "assistant",
            message.get("content", ""),
        )
        if not is_user and message.get("sources"):
            _render_sources(message["sources"])
        elif not is_user and message.get("is_grounded") is False:
            st.caption("No relevant context was found, so the answer is not grounded in the uploaded documents.")

suggested_prompt = None
if has_documents:
    suggested_questions = []
    newest_document = st.session_state.rag_latest_document
    if newest_document:
        if st.session_state.rag_suggested_questions_for != newest_document:
            try:
                document_chunks = _get_document_chunks(
                    collection_name,
                    newest_document,
                )
                questions = generate_suggested_questions(document_chunks)
            except Exception:
                logger.exception(
                    "Could not generate suggested questions for %s; using fallback questions.",
                    newest_document,
                )
                questions = FALLBACK_SUGGESTED_QUESTIONS
            st.session_state.rag_suggested_questions = questions
            st.session_state.rag_suggested_questions_for = newest_document
        suggested_questions = st.session_state.rag_suggested_questions
    if suggested_questions:
        st.markdown("#### Suggested questions")
        suggestion_columns = st.columns(len(suggested_questions))
        for column, question in zip(suggestion_columns, suggested_questions):
            if column.button(question, key=f"suggest_{question}"):
                suggested_prompt = question

st.markdown('<div class="chat-input-shell">', unsafe_allow_html=True)
prompt = suggested_prompt or st.chat_input(
    "Ask anything about your uploaded documents...", key="rag_chat_input"
)
st.markdown('</div>', unsafe_allow_html=True)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "timestamp": datetime.now().strftime("%H:%M")})
    with st.container():
        _render_chat_message("user", prompt)

    with st.container():
        st.markdown('<div class="typing-pill"><div class="typing-dots"><span></span><span></span><span></span></div><div>Searching documents…</div></div>', unsafe_allow_html=True)
        start_time = time.perf_counter()
        with st.spinner("Retrieving relevant chunks..."):
            context_chunks = retrieve_context(
                prompt,
                collection_name=collection_name,
                source_filter=selected_sources,
            )
        if not context_chunks:
            answer = "I do not have enough relevant context to answer that question confidently."
            sources = []
            is_grounded = False
            st.info("No relevant context was found, so the answer is not grounded in the uploaded documents.")
        else:
            st.markdown('<div class="typing-pill"><div class="typing-dots"><span></span><span></span><span></span></div><div>Generating answer…</div></div>', unsafe_allow_html=True)
            with st.spinner("Generating grounded answer..."):
                try:
                    response = generate_answer(prompt, context_chunks)
                    answer = response["answer"]
                    sources = response["sources"]
                    is_grounded = bool(response.get("grounded", False))
                except Exception as exc:
                    answer = "The answer could not be generated right now. Please check the Gemini setup and try again."
                    sources = []
                    is_grounded = False
                    st.error(str(exc))

        response_time_ms = int((time.perf_counter() - start_time) * 1000)
        _render_chat_message("assistant", answer)
        if sources:
            _render_sources(sources)
        elif not is_grounded:
            st.caption("No sources were used because no relevant context was found.")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "is_grounded": is_grounded,
            "timestamp": datetime.now().strftime("%H:%M"),
            "response_time_ms": response_time_ms,
        }
    )
    st.rerun()
