"""Client for embedding service compatible with the vLLM OpenAI endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import requests


@dataclass
class EmbeddingClient:
    base_url: str
    model: str
    api_key: str = ""
    timeout_seconds: float = 30.0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload: dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        url = f"{self.base_url.rstrip('/')}/embeddings"
        response = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout_seconds)
        if response.status_code >= 400:
            raise RuntimeError(f"embedding request failed: {response.status_code} {response.text}")

        body = response.json()
        if not isinstance(body, dict):
            raise RuntimeError("embedding response is not a JSON object")
        data = body.get("data")
        if not isinstance(data, list):
            raise RuntimeError("embedding response missing 'data' list")
        vectors: list[list[float]] = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise RuntimeError("embedding response malformed")
            vectors.append(item["embedding"])
        return vectors
