"""Ingestion workflow: manifest -> embeddings -> Qdrant upsert."""

from __future__ import annotations

from dataclasses import dataclass

from .chunk_format import build_retrieval_text, chunk_payload
from .embed_client import EmbeddingClient
from .manifest_models import read_manifest_jsonl
from .qdrant_client import QdrantStore, build_point


@dataclass
class IngestResult:
    total: int
    upserted: int
    failures: list[str]


def run_ingest(
    manifest_path: str,
    qdrant_url: str,
    qdrant_api_key: str,
    qdrant_collection: str,
    qdrant_vector_size: int,
    qdrant_distance: str,
    embedding_client: EmbeddingClient,
    batch_size: int = 32,
    qdrant_vector_name: str = "dense",
    recreate_collection: bool = False,
    payload_index_fields: list[str] | None = None,
) -> IngestResult:
    chunks = read_manifest_jsonl(manifest_path)
    store = QdrantStore(url=qdrant_url, api_key=qdrant_api_key)

    from .settings import QdrantCollectionConfig

    collection_cfg = QdrantCollectionConfig(
        vector_size=qdrant_vector_size,
        distance=qdrant_distance,
        vector_name=qdrant_vector_name,
        payload_index_fields=payload_index_fields or [],
    )
    store.ensure_collection(
        collection_name=qdrant_collection,
        settings=collection_cfg,
        force=recreate_collection,
    )

    upserted = 0
    failures: list[str] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [build_retrieval_text(chunk) for chunk in batch]

        try:
            vectors = embedding_client.embed_texts(texts)
        except Exception as exc:
            failures.append(f"batch at {start}: embedding failed: {exc}")
            continue

        points = []
        for chunk, vector, retrieval_text in zip(batch, vectors, texts):
            payload = chunk_payload(chunk, retrieval_text=retrieval_text)
            points.append(build_point(
                chunk_id=chunk.chunk_id,
                vector=list(vector),
                payload=payload,
                vector_name=qdrant_vector_name,
            ))
        store.upsert_points(qdrant_collection, points)
        upserted += len(points)

    return IngestResult(total=len(chunks), upserted=upserted, failures=failures)
