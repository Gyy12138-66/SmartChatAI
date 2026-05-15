from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid4())


@dataclass
class Citation:
    document_id: str
    chunk_id: str
    title: str
    score: float
    snippet: str


@dataclass
class Session:
    id: str = field(default_factory=new_id)
    visitor_id: str | None = None
    status: str = "open"
    created_at: datetime = field(default_factory=now_utc)
    updated_at: datetime = field(default_factory=now_utc)


@dataclass
class Message:
    session_id: str
    role: str
    content: str
    citations: list[Citation] = field(default_factory=list)
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=now_utc)


@dataclass
class Document:
    filename: str
    content_type: str
    path: str
    status: str = "pending"
    error: str | None = None
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=now_utc)
    updated_at: datetime = field(default_factory=now_utc)


@dataclass
class DocumentChunk:
    document_id: str
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    embedding: list[float]
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=now_utc)


@dataclass
class Feedback:
    session_id: str
    rating: str
    message_id: str | None = None
    comment: str | None = None
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=now_utc)


@dataclass
class HandoffTicket:
    session_id: str
    reason: str
    status: str = "open"
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=now_utc)
    resolved_at: datetime | None = None
