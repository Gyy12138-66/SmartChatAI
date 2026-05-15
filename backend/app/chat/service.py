from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
import json

from app.chat.handoff import HandoffDecision, HandoffPolicy
from app.chat.prompts import build_chat_messages
from app.core.config import Settings
from app.llm_gateway.client import ModelClient
from app.llm_gateway.types import ChatMessage
from app.rag.retriever import Retriever, SearchResult
from app.storage.in_memory import InMemoryStore
from app.storage.models import Citation, HandoffTicket, Message, Session


@dataclass(frozen=True)
class ChatResponse:
    session: Session
    user_message: Message
    assistant_message: Message
    citations: list[Citation]
    handoff: bool
    handoff_reason: str | None
    confidence: float


class ChatService:
    def __init__(
        self,
        store: InMemoryStore,
        retriever: Retriever,
        model_client: ModelClient,
        handoff_policy: HandoffPolicy,
        settings: Settings,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.model_client = model_client
        self.handoff_policy = handoff_policy
        self.settings = settings

    def create_session(self, visitor_id: str | None = None) -> Session:
        return self.store.create_session(visitor_id)

    def get_messages(self, session_id: str) -> list[Message]:
        return self.store.list_messages(session_id)

    def list_conversations(self) -> list[Session]:
        return self.store.list_sessions()

    async def send_user_message(self, session_id: str, content: str) -> ChatResponse:
        session = self.store.get_session(session_id)
        user_message = self.store.add_message(
            Message(session_id=session.id, role="user", content=content.strip())
        )
        retrieved = await self.retriever.search(
            content,
            top_k=self.settings.rag_top_k,
            min_score=self.settings.rag_min_score,
        )
        document_titles = self._document_titles(retrieved)
        citations = [
            result.to_citation(document_titles.get(result.chunk.document_id, "unknown"))
            for result in retrieved
        ]

        early_decision = self.handoff_policy.should_handoff(content, retrieved)
        if early_decision.should_handoff:
            return self._handoff_response(session, user_message, citations, early_decision)

        history = self.store.list_messages(session_id)
        prompt_messages = [
            ChatMessage(role=item["role"], content=item["content"])
            for item in build_chat_messages(content, history, retrieved, document_titles)
        ]
        completion = await self.model_client.chat(prompt_messages, stream=False)
        answer = completion.content.strip()

        final_decision = self.handoff_policy.should_handoff(content, retrieved, answer)
        if final_decision.should_handoff:
            return self._handoff_response(session, user_message, citations, final_decision)

        assistant_message = self.store.add_message(
            Message(session_id=session.id, role="assistant", content=answer, citations=citations)
        )
        return ChatResponse(
            session=self.store.get_session(session.id),
            user_message=user_message,
            assistant_message=assistant_message,
            citations=citations,
            handoff=False,
            handoff_reason=None,
            confidence=final_decision.confidence,
        )

    async def stream_user_message(self, session_id: str, content: str) -> AsyncIterator[str]:
        response = await self.send_user_message(session_id, content)
        yield _sse("metadata", _response_metadata(response))
        for token in _tokenize_for_stream(response.assistant_message.content):
            yield _sse("token", {"content": token})
        yield _sse("done", _response_metadata(response))

    def mark_handoff(self, session_id: str, reason: str = "manual") -> HandoffTicket:
        return self.store.create_handoff(HandoffTicket(session_id=session_id, reason=reason))

    def agent_reply(self, session_id: str, content: str) -> Message:
        self.store.update_session_status(session_id, "human_active")
        return self.store.add_message(Message(session_id=session_id, role="assistant", content=content))

    def _handoff_response(
        self,
        session: Session,
        user_message: Message,
        citations: list[Citation],
        decision: HandoffDecision,
    ) -> ChatResponse:
        self.store.create_handoff(HandoffTicket(session_id=session.id, reason=decision.reason))
        content = (
            "I cannot verify this from the available knowledge base with enough confidence. "
            "I have routed this conversation to a human agent."
        )
        assistant_message = self.store.add_message(
            Message(session_id=session.id, role="assistant", content=content, citations=citations)
        )
        return ChatResponse(
            session=self.store.get_session(session.id),
            user_message=user_message,
            assistant_message=assistant_message,
            citations=citations,
            handoff=True,
            handoff_reason=decision.reason,
            confidence=decision.confidence,
        )

    def _document_titles(self, retrieved: list[SearchResult]) -> dict[str, str]:
        titles: dict[str, str] = {}
        for result in retrieved:
            document_id = result.chunk.document_id
            if document_id not in titles:
                titles[document_id] = self.store.get_document(document_id).filename
        return titles


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _response_metadata(response: ChatResponse) -> dict:
    return {
        "session_id": response.session.id,
        "message_id": response.assistant_message.id,
        "handoff": response.handoff,
        "handoff_reason": response.handoff_reason,
        "confidence": response.confidence,
        "citations": [
            {
                "document_id": item.document_id,
                "chunk_id": item.chunk_id,
                "title": item.title,
                "score": item.score,
                "snippet": item.snippet,
            }
            for item in response.citations
        ],
    }


def _tokenize_for_stream(text: str) -> list[str]:
    tokens = text.split(" ")
    return [f"{token} " for token in tokens if token]
