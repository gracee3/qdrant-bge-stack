#!/usr/bin/env python3
"""Lightweight health checks for the local stack."""

from __future__ import annotations

import argparse
import os
import requests
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


def _ping(url: str) -> bool:
    try:
        response = requests.get(f"{url.rstrip('/')}/health", timeout=5)
        return response.status_code < 400
    except Exception:
        return False


def _read_config_path(config_path: str) -> dict[str, object]:
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "rb") as fh:
        return tomllib.load(fh)


def run(config_path: str | None = None) -> int:
    qdrant_cfg = {}
    embedding_cfg = {}
    rerank_cfg = {}

    if config_path:
        config_payload = _read_config_path(config_path)
        qdrant_cfg = config_payload.get("qdrant", {}) if isinstance(config_payload, dict) else {}
        embedding_cfg = config_payload.get("embedding", {}) if isinstance(config_payload, dict) else {}
        rerank_cfg = config_payload.get("rerank", {}) if isinstance(config_payload, dict) else {}

    qdrant_url = os.getenv("QDRANT_URL", str(qdrant_cfg.get("url", "http://localhost:6333")))
    embedding_url = os.getenv("EMBEDDING_URL", str(embedding_cfg.get("url", "http://localhost:8001/v1")))
    reranker_url = os.getenv(
        "RERANK_URL",
        os.getenv("RERANKER_URL", str(rerank_cfg.get("url", "http://localhost:8002/v1"))),
    )

    # Qdrant check
    try:
        response = requests.get(f"{qdrant_url.rstrip('/')}/collections", timeout=5)
        qdrant_ok = response.status_code < 400
    except Exception:
        qdrant_ok = False

    # Embedding service checks
    embed_ready = _ping(embedding_url)
    rerank_ready = _ping(reranker_url)

    print(f"qdrant={ 'ok' if qdrant_ok else 'fail' }")
    print(f"embedding={ 'ok' if embed_ready else 'fail' }")
    print(f"reranker={ 'ok' if rerank_ready else 'fail' }")

    return 0 if (qdrant_ok and embed_ready and rerank_ready) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    raise SystemExit(run(args.config))


if __name__ == "__main__":
    main()
