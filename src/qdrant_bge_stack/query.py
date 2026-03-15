"""Query command implementation."""

from __future__ import annotations

import json

from .embed_client import EmbeddingClient
from .rerank_client import RerankClient
from .retrieve import RetrievedChunk, run_query


def run_query_and_print(
    query: str,
    qdrant_url: str,
    qdrant_api_key: str,
    qdrant_collection: str,
    qdrant_vector_name: str,
    embedding_url: str,
    embedding_model: str,
    embedding_api_key: str,
    rerank_url: str | None,
    rerank_model: str | None,
    rerank_api_key: str | None,
    rerank_endpoint: str,
    retrieval_top_k: int,
    final_top_k: int,
    rerank_top_k: int,
    enable_rerank: bool,
    output: str = "json",
) -> list[dict]:
    embed_client = EmbeddingClient(
        base_url=embedding_url,
        model=embedding_model,
        api_key=embedding_api_key,
    )

    reranker: RerankClient | None = None
    if enable_rerank and rerank_url and rerank_model:
        reranker = RerankClient(
            base_url=rerank_url,
            model=rerank_model,
            api_key=rerank_api_key or "",
            endpoint=rerank_endpoint,
        )

    results = run_query(
        query,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        qdrant_collection=qdrant_collection,
        qdrant_vector_name=qdrant_vector_name,
        embedding_client=embed_client,
        retrieval_top_k=retrieval_top_k,
        final_top_k=final_top_k,
        rerank_top_k=rerank_top_k,
        reranker=reranker,
    )

    output_rows = [_format_result(result) for result in results]

    if output == "json":
        print(json.dumps({"query": query, "results": output_rows}, indent=2))
    else:
        for row in output_rows:
            snippet = row.get("canonical_text") or row.get("display_excerpt") or ""
            print(f"[{row['rank']}] {row['doc_id']} ({row['chunk_id']}) score={row['final_score']:.4f}")
            print(f"  {snippet[:220]}")

    return output_rows


def _format_result(result: RetrievedChunk) -> dict:
    citation = result.citation()
    citation.setdefault("canonical_text", citation.get("canonical_text", ""))
    citation.setdefault("display_excerpt", citation.get("display_excerpt", ""))
    citation.setdefault("doc_id", citation.get("doc_id", ""))
    citation.setdefault("source_path", citation.get("source_path", ""))
    citation.setdefault("chunk_id", citation.get("chunk_id", ""))
    return citation
