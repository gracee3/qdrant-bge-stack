"""RAG retrieval flow with optional reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .embed_client import EmbeddingClient
from .qdrant_client import QdrantStore
from .rerank_client import RerankClient


@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    vector_score: float
    rerank_score: float | None
    payload: dict[str, Any]

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.vector_score

    def citation(self) -> dict[str, Any]:
        citation = self.payload.copy()
        citation["rank"] = self.rank
        citation["vector_score"] = self.vector_score
        citation["rerank_score"] = self.rerank_score
        citation["final_score"] = self.final_score
        return citation


def run_query(
    query_text: str,
    qdrant_url: str,
    qdrant_api_key: str,
    qdrant_collection: str,
    qdrant_vector_name: str,
    embedding_client: EmbeddingClient,
    retrieval_top_k: int = 20,
    final_top_k: int = 5,
    rerank_top_k: int | None = None,
    reranker: RerankClient | None = None,
) -> list[RetrievedChunk]:
    store = QdrantStore(url=qdrant_url, api_key=qdrant_api_key)

    vectors = embedding_client.embed_texts([query_text])
    if not vectors:
        raise RuntimeError("embedding service returned no vectors for query text")
    query_vector = vectors[0]
    raw_hits = store.search(
        collection_name=qdrant_collection,
        query_vector=list(query_vector),
        limit=retrieval_top_k,
        vector_name=qdrant_vector_name,
    )

    candidates: list[RetrievedChunk] = []
    for idx, hit in enumerate(raw_hits, start=1):
        payload = hit.payload or {}
        chunk_id = payload.get("chunk_id", f"hit-{idx}")
        score = float(hit.score) if hit.score is not None else 0.0
        candidates.append(
            RetrievedChunk(
                rank=idx,
                chunk_id=chunk_id,
                vector_score=score,
                rerank_score=None,
                payload=payload,
            )
        )

    if not candidates:
        return []

    if reranker is None:
        for idx, chunk in enumerate(candidates[:final_top_k], start=1):
            chunk.rank = idx
        return candidates[:final_top_k]

    docs = [c.payload.get("retrieval_text", "") or c.payload.get("canonical_text", "") for c in candidates]
    if rerank_top_k is None:
        rerank_top_k = final_top_k
    reranked = reranker.rerank(query_text, docs, top_n=min(rerank_top_k, len(docs)))

    by_index = {idx: result for idx, result in enumerate(candidates)}
    ranked: list[RetrievedChunk] = []
    used: set[int] = set()

    for r in reranked:
        index = r.index
        if index not in by_index and (index - 1) in by_index:
            index = index - 1
        chunk = by_index.get(index)
        if chunk is None:
            continue
        chunk.rerank_score = r.score
        ranked.append(chunk)
        used.add(index)

    # Fill with any uncopied candidates to keep enough output if reranker returns fewer.
    for idx, chunk in by_index.items():
        if idx in used:
            continue
        ranked.append(chunk)

    ranked = sorted(ranked, key=lambda item: item.final_score, reverse=True)
    for rank, chunk in enumerate(ranked[:final_top_k], start=1):
        chunk.rank = rank

    return ranked[:final_top_k]
