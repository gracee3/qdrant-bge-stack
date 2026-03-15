"""Configuration loading for CLI commands and scripts.

Configuration is loaded from TOML files with explicit environment-variable overrides.
This keeps the runtime behavior stable for Make-driven workflows.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any, Dict
import json
import os
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


@dataclass(frozen=True)
class EmbeddingConfig:
    url: str
    model: str
    api_key: str = ""
    timeout_seconds: float = 30.0


@dataclass(frozen=True)
class RerankConfig:
    enabled: bool = True
    url: str = "http://localhost:8002/v1"
    model: str = "BAAI/bge-reranker-v2-m3"
    api_key: str = ""
    top_n: int = 10
    timeout_seconds: float = 30.0
    endpoint: str = "/v1/rerank"


@dataclass(frozen=True)
class QdrantConnectionConfig:
    url: str = "http://localhost:6333"
    api_key: str = ""
    collection_name: str = "respkit_chunks"
    vector_name: str = "dense"


@dataclass(frozen=True)
class QdrantCollectionConfig:
    vector_size: int = 1024
    distance: str = "Cosine"
    vector_name: str = "dense"
    payload_index_fields: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class IngestConfig:
    manifest_path: str
    id_field: str = "chunk_id"
    text_field: str = "canonical_text"
    batch_size: int = 32
    embedding: EmbeddingConfig = field(default_factory=lambda: EmbeddingConfig(
        url="http://localhost:8001/v1",
        model="BAAI/bge-m3",
    ))
    qdrant: QdrantConnectionConfig = field(default_factory=QdrantConnectionConfig)
    collection: QdrantCollectionConfig = field(default_factory=QdrantCollectionConfig)


@dataclass(frozen=True)
class QueryConfig:
    query: str
    qdrant: QdrantConnectionConfig
    embedding: EmbeddingConfig
    rerank: RerankConfig
    retrieval_top_k: int = 20
    final_top_k: int = 5
    output: str = "json"


@dataclass(frozen=True)
class QdrantInitConfig:
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    collections_file: str = "./configs/qdrant/collections.json"
    force_recreate: bool = False


def _boolish(value: str | bool | int | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y", "on"}


def _read_toml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}

    with path.open("rb") as fh:
        try:
            return tomllib.load(fh)
        except Exception as exc:
            raise RuntimeError(f"Invalid TOML config: {path}") from exc


def _resolve_path(candidate: str | None) -> str:
    if not candidate:
        return ""
    path = Path(candidate)
    if path.is_absolute():
        return str(path)
    return str((Path.cwd() / path).resolve())


def _load_embedding(cfg: Dict[str, Any], prefix: str) -> EmbeddingConfig:
    env_map = {
        "url": f"{prefix}_URL",
        "model": f"{prefix}_MODEL",
        "model_legacy": f"{prefix}_MODEL_NAME",
        "api_key": f"{prefix}_API_KEY",
        "timeout_seconds": f"{prefix}_TIMEOUT_SECONDS",
    }
    embedding_model = os.getenv(env_map["model"], os.getenv(env_map["model_legacy"], cfg.get("model", "BAAI/bge-m3")))
    return EmbeddingConfig(
        url=os.getenv(env_map["url"], cfg.get("url", "http://localhost:8001/v1")),
        model=embedding_model,
        api_key=os.getenv(env_map["api_key"], cfg.get("api_key", "")),
        timeout_seconds=float(os.getenv(env_map["timeout_seconds"], cfg.get("timeout_seconds", 30.0))),
    )


def _load_rerank(cfg: Dict[str, Any]) -> RerankConfig:
    env_map = {
        "enabled": "RERANK_ENABLED",
        "url": "RERANK_URL",
        "url_legacy": "RERANKER_URL",
        "model": "RERANK_MODEL",
        "model_legacy": "RERANKER_MODEL_NAME",
        "api_key": "RERANK_API_KEY",
        "api_key_legacy": "RERANKER_API_KEY",
        "top_n": "RERANK_TOP_N",
        "timeout_seconds": "RERANK_TIMEOUT_SECONDS",
        "endpoint": "RERANK_ENDPOINT",
        "endpoint_legacy": "RERANKER_ENDPOINT",
    }
    rerank_url = os.getenv(env_map["url"], os.getenv(env_map["url_legacy"], cfg.get("url", "http://localhost:8002/v1")))
    rerank_model = os.getenv(
        env_map["model"], os.getenv(env_map["model_legacy"], cfg.get("model", "BAAI/bge-reranker-v2-m3"))
    )
    rerank_api_key = os.getenv(
        env_map["api_key"], os.getenv(env_map["api_key_legacy"], cfg.get("api_key", ""))
    )
    return RerankConfig(
        enabled=_boolish(os.getenv(env_map["enabled"], cfg.get("enabled", True))),
        url=rerank_url,
        model=rerank_model,
        api_key=rerank_api_key,
        top_n=int(os.getenv(env_map["top_n"], cfg.get("top_n", 10))),
        timeout_seconds=float(os.getenv(env_map["timeout_seconds"], cfg.get("timeout_seconds", 30.0))),
        endpoint=os.getenv(env_map["endpoint"], os.getenv(env_map["endpoint_legacy"], cfg.get("endpoint", "/v1/rerank"))),
    )


def _load_qdrant_connection(cfg: Dict[str, Any]) -> QdrantConnectionConfig:
    return QdrantConnectionConfig(
        url=os.getenv("QDRANT_URL", cfg.get("url", "http://localhost:6333")),
        api_key=os.getenv("QDRANT_API_KEY", cfg.get("api_key", "")),
        collection_name=os.getenv("QDRANT_COLLECTION_NAME", cfg.get("collection_name", "respkit_chunks")),
        vector_name=cfg.get("vector_name", "dense"),
    )


def _load_qdrant_collection(cfg: Dict[str, Any]) -> QdrantCollectionConfig:
    return QdrantCollectionConfig(
        vector_size=int(os.getenv("QDRANT_VECTOR_SIZE", cfg.get("vector_size", cfg.get("collection_vector_size", 1024)))),
        distance=os.getenv("QDRANT_DISTANCE", cfg.get("distance", "Cosine")),
        vector_name=os.getenv("QDRANT_VECTOR_NAME", cfg.get("vector_name", "dense")),
        payload_index_fields=list(cfg.get("payload_index_fields", ["doc_id", "source_path", "title", "document_type", "date"])),
    )


def load_ingest_config(config_path: str) -> IngestConfig:
    base_file = Path(config_path)
    raw = _read_toml(base_file)

    manifest_cfg = raw.get("manifest", {})
    embedding_cfg = raw.get("embedding", {})
    qdrant_cfg = raw.get("qdrant", {})

    manifest_path = _resolve_path(os.getenv("MANIFEST_PATH", manifest_cfg.get("path", "./data/manifests/sample_manifest.jsonl")))
    id_field = os.getenv("MANIFEST_ID_FIELD", manifest_cfg.get("id_field", "chunk_id"))
    text_field = os.getenv("MANIFEST_TEXT_FIELD", manifest_cfg.get("text_field", "canonical_text"))

    return IngestConfig(
        manifest_path=manifest_path,
        id_field=id_field,
        text_field=text_field,
        batch_size=int(os.getenv("INGEST_BATCH_SIZE", manifest_cfg.get("batch_size", 32))),
        embedding=_load_embedding(embedding_cfg, "EMBEDDING"),
        qdrant=_load_qdrant_connection(qdrant_cfg),
        collection=_load_qdrant_collection(qdrant_cfg),
    )


def load_query_config(query_text: str, config_path: str) -> QueryConfig:
    base_file = Path(config_path)
    raw = _read_toml(base_file)

    embedding_cfg = raw.get("embedding", {})
    qdrant_cfg = raw.get("qdrant", {})
    rerank_cfg = raw.get("rerank", {})
    query_cfg = raw.get("query", {})

    return QueryConfig(
        query=query_text,
        qdrant=_load_qdrant_connection(qdrant_cfg),
        embedding=_load_embedding(embedding_cfg, "EMBEDDING"),
        rerank=_load_rerank(rerank_cfg),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", query_cfg.get("retrieval_top_k", 20))),
        final_top_k=int(os.getenv("FINAL_TOP_K", query_cfg.get("final_top_k", 5))),
        output=os.getenv("QUERY_OUTPUT", query_cfg.get("output", "json")),
    )


def load_qdrant_init_config(config_path: str) -> QdrantInitConfig:
    base_file = Path(config_path)
    raw = _read_toml(base_file)
    qdrant_cfg = raw.get("qdrant", {})

    return QdrantInitConfig(
        qdrant_url=os.getenv("QDRANT_URL", qdrant_cfg.get("url", "http://localhost:6333")),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", qdrant_cfg.get("api_key", "")),
        collections_file=_resolve_path(os.getenv("QDRANT_COLLECTIONS_FILE", qdrant_cfg.get("collections_file", "./configs/qdrant/collections.json"))),
        force_recreate=_boolish(os.getenv("QDRANT_FORCE_RECREATE", qdrant_cfg.get("force_recreate", False))),
    )


def read_collections_config(path: str) -> dict[str, Any]:
    collections_path = Path(path)
    if not collections_path.exists():
        raise FileNotFoundError(f"Collections file not found: {path}")

    with collections_path.open("r", encoding="utf-8") as fh:
        try:
            payload = json.load(fh)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON collections config: {path}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("collections.json must contain a top-level object")

    collections = payload.get("collections")
    if not isinstance(collections, list) or not collections:
        raise RuntimeError("collections.json must include a non-empty 'collections' list")

    return payload
