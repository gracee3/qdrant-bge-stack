"""Command-line interface for qdrant-bge-stack."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import __version__
from .embed_client import EmbeddingClient
from .ingest import run_ingest
from .query import run_query_and_print
from .settings import (
    load_ingest_config,
    load_query_config,
    load_qdrant_init_config,
    read_collections_config,
)
from .qdrant_client import QdrantStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="qdrant-bge-stack CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest a respkit JSONL manifest into Qdrant")
    ingest.add_argument("--config", default="configs/app/ingest.toml", help="Path to ingest config")
    ingest.add_argument("--manifest", default=None, help="Override manifest path")
    ingest.add_argument("--recreate", action="store_true", help="Recreate collection before upsert")
    ingest.add_argument("--batch-size", type=int, default=None, help="Override batch size")

    query = sub.add_parser("query", help="Run retrieval + optional rerank")
    query.add_argument("--config", default="configs/app/query.toml", help="Path to query config")
    query.add_argument("--query", required=True, help="Query text")
    query.add_argument("--retrieval-top-k", type=int, default=None, help="Candidates from dense retrieval")
    query.add_argument("--final-top-k", type=int, default=None, help="Final result count")
    query.add_argument("--no-rerank", action="store_true", help="Disable reranker")
    query.add_argument("--output", choices=["json", "text"], default=None, help="Output format")

    init_qdrant = sub.add_parser("init-qdrant", help="Create/recreate configured Qdrant collections")
    init_qdrant.add_argument("--config", default="configs/app/qdrant.toml", help="Path to qdrant init config")
    init_qdrant.add_argument("--force", action="store_true", help="Recreate collections even if present")

    return parser


def cmd_ingest(cfg_path: str, manifest_override: str | None, recreate: bool, batch_size: int | None) -> int:
    cfg = load_ingest_config(cfg_path)
    if manifest_override:
        manifest_path = manifest_override
        if not os.path.isabs(manifest_path):
            manifest_path = str(Path(manifest_path))
        cfg = cfg.__class__(
            manifest_path=manifest_path,
            id_field=cfg.id_field,
            text_field=cfg.text_field,
            batch_size=cfg.batch_size,
            embedding=cfg.embedding,
            qdrant=cfg.qdrant,
            collection=cfg.collection,
        )

    if batch_size is not None:
        cfg = cfg.__class__(
            manifest_path=cfg.manifest_path,
            id_field=cfg.id_field,
            text_field=cfg.text_field,
            batch_size=batch_size,
            embedding=cfg.embedding,
            qdrant=cfg.qdrant,
            collection=cfg.collection,
        )

    result = run_ingest(
        manifest_path=cfg.manifest_path,
        qdrant_url=cfg.qdrant.url,
        qdrant_api_key=cfg.qdrant.api_key,
        qdrant_collection=cfg.qdrant.collection_name,
        qdrant_vector_size=cfg.collection.vector_size,
        qdrant_distance=cfg.collection.distance,
        embedding_client=EmbeddingClient(
            base_url=cfg.embedding.url,
            model=cfg.embedding.model,
            api_key=cfg.embedding.api_key,
            timeout_seconds=cfg.embedding.timeout_seconds,
        ),
        batch_size=cfg.batch_size,
        qdrant_vector_name=cfg.collection.vector_name,
        recreate_collection=recreate,
        payload_index_fields=cfg.collection.payload_index_fields,
    )

    print(json.dumps(
        {
            "manifest": cfg.manifest_path,
            "total": result.total,
            "upserted": result.upserted,
            "failures": result.failures,
        },
        indent=2,
    ))
    return 0 if not result.failures else 2


def cmd_query(
    cfg_path: str,
    query_text: str,
    retrieval_top_k: int | None,
    final_top_k: int | None,
    disable_rerank: bool,
    output: str | None,
) -> int:
    cfg = load_query_config(query_text, cfg_path)

    if retrieval_top_k is not None:
        cfg = cfg.__class__(
            query=cfg.query,
            qdrant=cfg.qdrant,
            embedding=cfg.embedding,
            rerank=cfg.rerank,
            retrieval_top_k=retrieval_top_k,
            final_top_k=cfg.final_top_k,
            output=cfg.output,
        )

    if final_top_k is not None:
        cfg = cfg.__class__(
            query=cfg.query,
            qdrant=cfg.qdrant,
            embedding=cfg.embedding,
            rerank=cfg.rerank,
            retrieval_top_k=cfg.retrieval_top_k,
            final_top_k=final_top_k,
            output=cfg.output,
        )

    if output is not None:
        cfg = cfg.__class__(
            query=cfg.query,
            qdrant=cfg.qdrant,
            embedding=cfg.embedding,
            rerank=cfg.rerank,
            retrieval_top_k=cfg.retrieval_top_k,
            final_top_k=cfg.final_top_k,
            output=output,
        )

    run_query_and_print(
        query=cfg.query,
        qdrant_url=cfg.qdrant.url,
        qdrant_api_key=cfg.qdrant.api_key,
        qdrant_collection=cfg.qdrant.collection_name,
        qdrant_vector_name=cfg.qdrant.vector_name,
        embedding_url=cfg.embedding.url,
        embedding_model=cfg.embedding.model,
        embedding_api_key=cfg.embedding.api_key,
        rerank_url=cfg.rerank.url,
        rerank_model=cfg.rerank.model,
        rerank_api_key=cfg.rerank.api_key,
        rerank_endpoint=cfg.rerank.endpoint,
        retrieval_top_k=cfg.retrieval_top_k,
        final_top_k=cfg.final_top_k,
        rerank_top_k=cfg.rerank.top_n,
        enable_rerank=cfg.rerank.enabled and not disable_rerank,
        output=cfg.output,
    )

    return 0


def cmd_init_qdrant(cfg_path: str, force: bool) -> int:
    init_cfg = load_qdrant_init_config(cfg_path)
    init_cfg = init_cfg.__class__(
        qdrant_url=init_cfg.qdrant_url,
        qdrant_api_key=init_cfg.qdrant_api_key,
        collections_file=init_cfg.collections_file,
        force_recreate=init_cfg.force_recreate or force,
    )

    collections_payload = read_collections_config(init_cfg.collections_file)
    store = QdrantStore(url=init_cfg.qdrant_url, api_key=init_cfg.qdrant_api_key)

    for collection in collections_payload.get("collections", []):
        from .settings import QdrantCollectionConfig

        qdrant_collection_cfg = QdrantCollectionConfig(
            vector_size=collection.get("vector_size", 1024),
            distance=collection.get("distance", "Cosine"),
            vector_name=collection.get("vector_name", "dense"),
            payload_index_fields=[
                idx.get("field_name") for idx in collection.get("payload_indexes", [])
                if isinstance(idx, dict) and idx.get("field_name")
            ],
        )

        store.ensure_collection(
            collection_name=collection["name"],
            settings=qdrant_collection_cfg,
            force=init_cfg.force_recreate,
        )

    print(f"Initialized collections from {init_cfg.collections_file}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        return cmd_ingest(args.config, args.manifest, args.recreate, args.batch_size)
    if args.command == "query":
        return cmd_query(
            cfg_path=args.config,
            query_text=args.query,
            retrieval_top_k=args.retrieval_top_k,
            final_top_k=args.final_top_k,
            disable_rerank=args.no_rerank,
            output=args.output,
        )
    if args.command == "init-qdrant":
        return cmd_init_qdrant(cfg_path=args.config, force=args.force)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
