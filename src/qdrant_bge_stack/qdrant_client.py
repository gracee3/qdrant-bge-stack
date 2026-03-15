"""Qdrant client abstraction used by ingest and query flows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import Distance, PointStruct, VectorParams
except ModuleNotFoundError:
    class _DistanceFallback:
        COSINE = "cosine"
        DOT = "dot"
        EUCLID = "euclid"
        MANHATTAN = "manhattan"

    QdrantClient = None
    Distance = _DistanceFallback
    PointStruct = Any
    VectorParams = Any

from .settings import QdrantCollectionConfig


_DISTANCE_MAP = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclid": Distance.EUCLID,
    "euclidean": Distance.EUCLID,
    "manhattan": Distance.MANHATTAN,
}


def _resolve_distance(distance: str) -> Distance:
    return _DISTANCE_MAP.get(str(distance).strip().lower(), Distance.COSINE)


@dataclass
class QdrantStore:
    url: str
    api_key: str = ""

    def __post_init__(self) -> None:
        if QdrantClient is None:
            raise ModuleNotFoundError(
                "qdrant-client is required for qdrant operations. "
                "Install dependencies with: pip install -r requirements.txt"
            )
        self.client = QdrantClient(url=self.url, api_key=self.api_key or None)

    def collection_exists(self, collection_name: str) -> bool:
        collections = self.client.get_collections().collections
        return any(item.name == collection_name for item in collections)

    def create_collection(self, collection_name: str, settings: QdrantCollectionConfig) -> None:
        self.client.recreate_collection(
            collection_name=collection_name,
            vectors_config={
                settings.vector_name: VectorParams(
                    size=settings.vector_size,
                    distance=_resolve_distance(settings.distance),
                )
            },
        )
        for field_name in settings.payload_index_fields:
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema="keyword",
                )
            except Exception:
                # Keep indexing best-effort to avoid hard failures for non-indexable fields.
                continue

    def ensure_collection(self, collection_name: str, settings: QdrantCollectionConfig, force: bool = False) -> None:
        if self.collection_exists(collection_name):
            if force:
                self.client.delete_collection(collection_name=collection_name)
            else:
                return
        self.create_collection(collection_name, settings)

    def upsert_points(self, collection_name: str, points: list[PointStruct]) -> None:
        if not points:
            return
        self.client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int,
        vector_name: str = "dense",
    ) -> list[Any]:
        return self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            using=vector_name,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )


def build_point(chunk_id: str, vector: list[float], payload: dict[str, Any], vector_name: str = "dense") -> PointStruct:
    return PointStruct(
        id=chunk_id,
        vector={vector_name: vector},
        payload=payload,
    )
