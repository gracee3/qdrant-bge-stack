"""Client for reranking service compatible with vLLM rerank endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import requests



@dataclass
class RerankResult:
    index: int
    score: float


@dataclass
class RerankClient:
    base_url: str
    model: str
    api_key: str = ""
    timeout_seconds: float = 30.0
    endpoint: str = "/v1/rerank"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            f"{self.base_url.rstrip('/')}/{path.lstrip('/')}",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        return response.json()

    def _parse_rerank_like(self, payload: dict[str, Any]) -> list[RerankResult]:
        if "results" in payload and isinstance(payload["results"], list):
            parsed = []
            for item in payload["results"]:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("relevance_score")
                if idx is None or score is None:
                    continue
                parsed.append(RerankResult(index=int(idx), score=float(score)))
            return parsed

        if "data" in payload and isinstance(payload["data"], list):
            parsed = []
            for item in payload["data"]:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("score")
                if idx is None or score is None:
                    continue
                parsed.append(RerankResult(index=int(idx), score=float(score)))
            return parsed

        return []

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        if not documents:
            return []
        top_n = min(top_n, len(documents))

        # Primary vLLM-style path: /v1/rerank
        rerank_payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        }

        candidate_paths = [self.endpoint or "/v1/rerank"]
        for path in ["/v1/rerank", "/rerank", "/score"]:
            if path not in candidate_paths:
                candidate_paths.append(path)
        last_error: Exception | None = None

        for path in candidate_paths:
            try:
                payload = self._post(path, rerank_payload if "score" not in path else {
                    "model": self.model,
                    "text_1": query,
                    "text_2": documents,
                    "top_n": top_n,
                })
                parsed = self._parse_rerank_like(payload)
                if parsed:
                    return parsed
                # If endpoint returns an empty payload but status is OK, keep probing fallback.
            except requests.HTTPError as exc:
                last_error = exc
                continue
            except Exception as exc:
                last_error = exc
                continue

        if isinstance(last_error, Exception):
            raise RuntimeError(f"rerank request failed: {last_error}")
        return []
