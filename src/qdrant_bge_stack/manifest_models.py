"""Manifest record model and JSONL loader for respkit chunk manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json


REQUIRED_FIELDS = {
    "doc_id",
    "chunk_id",
    "chunk_index",
    "source_path",
    "title",
    "document_type",
    "date",
    "tags",
    "entities",
    "canonical_text",
    "display_excerpt",
    "char_start",
    "char_end",
}


@dataclass
class ManifestChunk:
    doc_id: str
    chunk_id: str
    chunk_index: int
    source_path: str
    title: str
    document_type: str
    date: str
    tags: list[str]
    entities: list[str]
    canonical_text: str
    display_excerpt: str
    char_start: int
    char_end: int
    metadata: dict[str, Any]

    @classmethod
    def from_dict(cls, record: dict[str, Any], *, filename: str, line_no: int) -> "ManifestChunk":
        missing = sorted(field for field in REQUIRED_FIELDS if field not in record)
        if missing:
            raise ValueError(f"{filename}:{line_no}: missing required fields: {', '.join(missing)}")

        chunk_id = record.get("chunk_id")
        doc_id = record.get("doc_id")
        source_path = record.get("source_path")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{filename}:{line_no}: chunk_id must be a non-empty string")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{filename}:{line_no}: doc_id must be a non-empty string")
        if not isinstance(source_path, str) or not source_path.strip():
            raise ValueError(f"{filename}:{line_no}: source_path must be a non-empty string")

        chunk_index = record.get("chunk_index")
        if not isinstance(chunk_index, int):
            raise ValueError(f"{filename}:{line_no}: chunk_index must be an integer")

        for int_field in ["char_start", "char_end"]:
            value = record.get(int_field)
            if not isinstance(value, int):
                raise ValueError(f"{filename}:{line_no}: {int_field} must be an integer")

        canonical_text = str(record.get("canonical_text", "")).strip()
        display_excerpt = str(record.get("display_excerpt", "")).strip()
        if not canonical_text:
            raise ValueError(f"{filename}:{line_no}: canonical_text cannot be empty")

        tags = record.get("tags")
        entities = record.get("entities")
        if not isinstance(tags, list):
            raise ValueError(f"{filename}:{line_no}: tags must be a list")
        if not isinstance(entities, list):
            raise ValueError(f"{filename}:{line_no}: entities must be a list")

        metadata = record.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError(f"{filename}:{line_no}: metadata must be a JSON object")

        return cls(
            doc_id=doc_id.strip(),
            chunk_id=chunk_id.strip(),
            chunk_index=chunk_index,
            source_path=source_path.strip(),
            title=str(record.get("title", "")).strip(),
            document_type=str(record.get("document_type", "")).strip(),
            date=str(record.get("date", "")).strip(),
            tags=[str(tag) for tag in tags],
            entities=[str(entity) for entity in entities],
            canonical_text=canonical_text,
            display_excerpt=display_excerpt,
            char_start=int(record["char_start"]),
            char_end=int(record["char_end"]),
            metadata=dict(metadata),
        )

    def citation(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "title": self.title,
            "document_type": self.document_type,
            "date": self.date,
            "display_excerpt": self.display_excerpt,
        }


def read_manifest_jsonl(path: str) -> list[ManifestChunk]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"manifest file not found: {path}")

    chunks: list[ManifestChunk] = []
    seen_chunk_ids: set[str] = set()
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: each manifest row must be an object")
            chunk = ManifestChunk.from_dict(record, filename=str(file_path), line_no=line_no)
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(f"{path}:{line_no}: duplicate chunk_id '{chunk.chunk_id}'")
            seen_chunk_ids.add(chunk.chunk_id)
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"manifest file is empty: {path}")
    return chunks
