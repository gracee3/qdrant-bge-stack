"""Text construction helpers for retrieval/index payloads."""

from __future__ import annotations

from dataclasses import asdict
from .manifest_models import ManifestChunk


def build_retrieval_text(chunk: ManifestChunk) -> str:
    parts: list[str] = [
        f"Title: {chunk.title}",
        f"Document ID: {chunk.doc_id}",
        f"Chunk ID: {chunk.chunk_id}",
        f"Source: {chunk.source_path}",
        f"Type: {chunk.document_type}",
        f"Date: {chunk.date}",
    ]

    if chunk.tags:
        parts.append(f"Tags: {', '.join(chunk.tags)}")

    if chunk.entities:
        parts.append(f"Entities: {', '.join(chunk.entities)}")

    parts.append("Chunk Content:\n" + chunk.canonical_text.strip())
    return "\n".join(part for part in parts if part)


def chunk_payload(chunk: ManifestChunk, retrieval_text: str | None = None) -> dict:
    payload = asdict(chunk)
    payload["retrieval_text"] = retrieval_text or build_retrieval_text(chunk)
    return payload
