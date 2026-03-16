#!/usr/bin/env python3
"""Lightweight health checks for the local stack."""

from __future__ import annotations

import argparse
import os
import time
import requests
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


def _ping(url: str) -> bool:
    normalized = url.rstrip("/")
    candidate_bases = [normalized]
    if normalized.endswith("/v1"):
        candidate_bases.append(normalized[:-len("/v1")].rstrip("/"))

    candidate_paths = ["/health", "/v1/health"]
    for base in dict.fromkeys(filter(None, candidate_bases)).keys():
        for path in candidate_paths:
            if path == "/v1/health" and not base.endswith("/v1"):
                continue
            candidate = f"{base}{path}"
            try:
                response = requests.get(candidate, timeout=5)
                if response.status_code < 400:
                    return True
            except Exception:
                continue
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
    embedding_url = os.getenv("EMBEDDING_URL", str(embedding_cfg.get("url", "http://localhost:8010/v1")))
    reranker_url = os.getenv(
        "RERANK_URL",
        os.getenv("RERANKER_URL", str(rerank_cfg.get("url", "http://localhost:8011/v1"))),
    )

    # Qdrant check
    try:
        response = requests.get(f"{qdrant_url.rstrip('/')}/collections", timeout=5)
        qdrant_ok = response.status_code < 400
    except Exception:
        qdrant_ok = False

    def _wait_for(url: str, label: str, retries: int = 30, delay_seconds: float = 2.0) -> bool:
        for _ in range(retries):
            if _ping(url):
                return True
            time.sleep(delay_seconds)
        print(f"{label}=not ready after retries")
        return False

    # Embedding service checks
    embed_ready = _wait_for(embedding_url, "embedding")
    rerank_ready = _wait_for(reranker_url, "reranker")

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
