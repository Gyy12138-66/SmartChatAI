from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from app.rag.embeddings import EmbeddingClient
from app.storage.models import Citation, DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float

    def to_citation(self, title: str) -> Citation:
        snippet = self.chunk.content[:260].strip()
        if len(self.chunk.content) > len(snippet):
            snippet = f"{snippet}..."
        return Citation(
            document_id=self.chunk.document_id,
            chunk_id=self.chunk.id,
            title=title,
            score=round(self.score, 4),
            snippet=snippet,
        )


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}

    def upsert(self, chunks: list[DocumentChunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk

    def delete_document(self, document_id: str) -> None:
        ids = [chunk_id for chunk_id, chunk in self._chunks.items() if chunk.document_id == document_id]
        for chunk_id in ids:
            del self._chunks[chunk_id]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        filters = filters or {}
        results: list[SearchResult] = []
        for chunk in self._chunks.values():
            if not _matches_filters(chunk, filters):
                continue
            score = cosine_similarity(query_embedding, chunk.embedding)
            results.append(SearchResult(chunk=chunk, score=score))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]


class Retriever:
    def __init__(self, embedding_client: EmbeddingClient, vector_store: InMemoryVectorStore) -> None:
        self.embedding_client = embedding_client
        self.vector_store = vector_store

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        query_embedding = (await self.embedding_client.embed([query]))[0]
        results = self.vector_store.search(query_embedding, top_k=top_k, filters=filters)
        if min_score is None:
            return results
        return [result for result in results if result.score >= min_score]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _matches_filters(chunk: DocumentChunk, filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        if key == "document_id" and chunk.document_id != expected:
            return False
        if key != "document_id" and chunk.metadata.get(key) != expected:
            return False
    return True
