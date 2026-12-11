"""Document ingestion pipeline for the RAG chatbot.

This module teaches the first half of the RAG story: documents are loaded,
chunked into smaller pieces, embedded, and stored so later retrieval can find
relevant context quickly.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import time
from typing import Sequence

from pypdf import PdfReader

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
)
from resources import get_chroma_client, get_embedding_model


def get_collection(collection_name: str = COLLECTION_NAME):
    """Return the persistent Chroma collection used for document storage."""
    return get_chroma_client().get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _extract_text(reader: PdfReader) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))
    return pages


def extract_text_from_pdf(file_path: Path) -> list[tuple[int, str]]:
    """Read a PDF and return a list of (page_number, text) pairs."""
    return _extract_text(PdfReader(str(file_path)))


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into roughly ``chunk_size``-character chunks with overlap."""
    if not text.strip():
        return []

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than it.")

    normalized_text = " ".join(text.split())
    if len(normalized_text) <= chunk_size:
        return [normalized_text]

    chunks: list[str] = []
    start = 0
    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        if end < len(normalized_text):
            word_boundary = normalized_text.rfind(" ", start, end)
            if word_boundary > start:
                end = word_boundary

        chunk = normalized_text[start:end].strip()
        if chunk.strip():
            chunks.append(chunk)
        if end == len(normalized_text):
            break

        next_start = max(start + 1, end - overlap)
        next_boundary = normalized_text.find(" ", next_start, end)
        if next_boundary >= 0:
            next_start = next_boundary + 1
        start = next_start
    return chunks


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def is_already_indexed(collection, source_name: str) -> bool:
    """Check whether a document from the same source has already been indexed."""
    try:
        result = collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        for metadata in metadatas:
            if isinstance(metadata, list):
                for item in metadata:
                    if isinstance(item, dict) and item.get("source") == source_name:
                        return True
            elif isinstance(metadata, dict) and metadata.get("source") == source_name:
                return True
    except Exception:
        return False
    return False


def _ingest_documents(
    documents: Sequence[tuple[str, bytes]],
    collection_name: str,
) -> dict[str, object]:
    collection = get_collection(collection_name)
    model = get_embedding_model()

    documents_to_embed: list[str] = []
    metadatas: list[dict[str, object]] = []
    ids: list[str] = []
    ingested_documents: list[str] = []
    skipped_documents: list[str] = []

    for source_name, pdf_bytes in documents:
        if is_already_indexed(collection, source_name):
            skipped_documents.append(source_name)
            continue

        pages = _extract_text(PdfReader(BytesIO(pdf_bytes)))
        if not pages:
            skipped_documents.append(source_name)
            continue

        indexed_at = time.time()
        for page_number, page_text in pages:
            chunks = chunk_text(page_text)
            for chunk_index, chunk in enumerate(chunks):
                documents_to_embed.append(chunk)
                metadatas.append(
                    {
                        "source": source_name,
                        "page": page_number,
                        "chunk_index": chunk_index,
                        "chunk_hash": _hash_text(chunk),
                        "indexed_at": indexed_at,
                    }
                )
                ids.append(
                    f"{Path(source_name).stem}-{page_number}-{chunk_index}-{_hash_text(chunk)}"
                )

        ingested_documents.append(source_name)

    if documents_to_embed:
        embeddings = model.encode(documents_to_embed, convert_to_numpy=True)
        collection.add(
            ids=ids,
            documents=documents_to_embed,
            metadatas=metadatas,
            embeddings=embeddings.tolist(),
        )

    return {
        "ingested": ingested_documents,
        "skipped": skipped_documents,
        "chunk_count": len(documents_to_embed),
    }


def ingest_pdfs(
    file_paths: Sequence[Path | str],
    collection_name: str = COLLECTION_NAME,
) -> dict[str, object]:
    """Ingest PDFs from local paths, retaining the existing local-file workflow."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    persisted_paths: list[Path] = []
    for file_path in file_paths:
        path = Path(file_path)
        if not path.exists():
            continue
        destination = DATA_DIR / path.name
        if not destination.exists():
            destination.write_bytes(path.read_bytes())
        persisted_paths.append(destination)

    return _ingest_documents(
        [(path.name, path.read_bytes()) for path in persisted_paths],
        collection_name,
    )


def ingest_uploaded_pdfs(
    uploaded_files: Sequence[tuple[str, bytes]],
    collection_name: str,
) -> dict[str, object]:
    """Ingest uploaded PDFs from memory without writing shared local files."""
    return _ingest_documents(uploaded_files, collection_name)


def get_indexed_documents(collection_name: str = COLLECTION_NAME) -> list[str]:
    """Return the list of document names currently stored in Chroma."""
    collection = get_collection(collection_name)
    result = collection.get(include=["metadatas"])
    seen: set[str] = set()
    metadatas = result.get("metadatas") or []
    for metadata in metadatas:
        if isinstance(metadata, list):
            for item in metadata:
                if isinstance(item, dict):
                    source = item.get("source")
                    if source:
                        seen.add(str(source))
        elif isinstance(metadata, dict):
            source = metadata.get("source")
            if source:
                seen.add(str(source))
    return sorted(seen)


def get_document_stats(collection_name: str = COLLECTION_NAME) -> dict[str, int]:
    """Return simple document and chunk statistics for the sidebar UI."""
    collection = get_collection(collection_name)
    result = collection.get(include=["documents"])
    docs = result.get("documents") or []
    return {
        "document_count": len(get_indexed_documents(collection_name)),
        "chunk_count": len(docs),
    }
