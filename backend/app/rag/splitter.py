from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TextChunk:
    content: str
    metadata: dict[str, Any]


class TextSplitter:
    def __init__(self, chunk_size: int = 900, overlap: int = 140) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap cannot be negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[TextChunk]:
        source_metadata = metadata or {}
        normalized = _normalize_text(text)
        if not normalized:
            return []

        chunks: list[TextChunk] = []
        start = 0
        index = 0
        while start < len(normalized):
            hard_end = min(start + self.chunk_size, len(normalized))
            end = _best_boundary(normalized, start, hard_end)
            content = normalized[start:end].strip()
            if content:
                chunk_metadata = {
                    **source_metadata,
                    "chunk_index": index,
                    "start_offset": start,
                    "end_offset": end,
                }
                chunks.append(TextChunk(content=content, metadata=chunk_metadata))
                index += 1
            if end >= len(normalized):
                break
            start = max(end - self.overlap, start + 1)
        return chunks


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    compact_lines: list[str] = []
    blank_seen = False
    for line in lines:
        if not line:
            if not blank_seen:
                compact_lines.append("")
            blank_seen = True
            continue
        compact_lines.append(line)
        blank_seen = False
    return "\n".join(compact_lines).strip()


def _best_boundary(text: str, start: int, hard_end: int) -> int:
    if hard_end >= len(text):
        return len(text)

    window = text[start:hard_end]
    boundary_candidates = [
        window.rfind("\n\n"),
        window.rfind("\n"),
        window.rfind(". "),
        window.rfind("? "),
        window.rfind("! "),
        window.rfind("; "),
        window.rfind(", "),
        window.rfind(" "),
    ]
    best = max(boundary_candidates)
    min_size = max(80, int((hard_end - start) * 0.55))
    if best >= min_size:
        return start + best + 1
    return hard_end
