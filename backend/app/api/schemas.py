from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    visitor_id: str | None = None


class ChatMessageRequest(BaseModel):
    content: str = Field(min_length=1)
    stream: bool = False


class FeedbackRequest(BaseModel):
    message_id: str | None = None
    rating: str
    comment: str | None = None


class ManualHandoffRequest(BaseModel):
    reason: str = "manual"


class AgentReplyRequest(BaseModel):
    content: str = Field(min_length=1)


class ApiResponse(BaseModel):
    data: Any
