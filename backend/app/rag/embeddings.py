from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Protocol

import httpx


class EmbeddingError(RuntimeError):
    pass


class EmbeddingClient(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        pass


class HashingEmbeddingClient:
    def __init__(self, dimensions: int = 384) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = _tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


@dataclass
class OpenAICompatibleEmbeddingClient:
    base_url: str
    api_key: str
    model: str
    dimensions: int = 384
    timeout_seconds: int = 30
    http_client: httpx.AsyncClient | None = None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "input": texts,
                    "dimensions": self.dimensions,
                },
            )
            response.raise_for_status()
            payload = response.json()
            data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
            embeddings = [item["embedding"] for item in data]
            if len(embeddings) != len(texts):
                raise EmbeddingError("embedding response length did not match request")
            return embeddings
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"embedding provider failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", text.lower())
    cjk_chars = [item for item in words if re.fullmatch(r"[\u4e00-\u9fff]", item)]
    cjk_bigrams = [f"{left}{right}" for left, right in zip(cjk_chars, cjk_chars[1:], strict=False)]
    return words + cjk_bigrams
