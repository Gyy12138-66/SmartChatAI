from __future__ import annotations

from dataclasses import replace
from threading import RLock

from app.storage.models import (
    Document,
    DocumentChunk,
    Feedback,
    HandoffTicket,
    Message,
    Session,
    now_utc,
)


class NotFoundError(KeyError):
    pass


class InMemoryStore:
    def __init__(self) -> None:
        self._lock = RLock()
        self.sessions: dict[str, Session] = {}
        self.messages: dict[str, list[Message]] = {}
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, list[DocumentChunk]] = {}
        self.feedback: list[Feedback] = []
        self.handoffs: dict[str, HandoffTicket] = {}

    def create_session(self, visitor_id: str | None = None) -> Session:
        with self._lock:
            session = Session(visitor_id=visitor_id)
            self.sessions[session.id] = session
            self.messages[session.id] = []
            return session

    def get_session(self, session_id: str) -> Session:
        with self._lock:
            try:
                return self.sessions[session_id]
            except KeyError as exc:
                raise NotFoundError(f"session not found: {session_id}") from exc

    def list_sessions(self) -> list[Session]:
        with self._lock:
            return sorted(self.sessions.values(), key=lambda item: item.updated_at, reverse=True)

    def update_session_status(self, session_id: str, status: str) -> Session:
        with self._lock:
            session = self.get_session(session_id)
            updated = replace(session, status=status, updated_at=now_utc())
            self.sessions[session_id] = updated
            return updated

    def add_message(self, message: Message) -> Message:
        with self._lock:
            self.get_session(message.session_id)
            self.messages.setdefault(message.session_id, []).append(message)
            session = self.sessions[message.session_id]
            self.sessions[message.session_id] = replace(session, updated_at=now_utc())
            return message

    def list_messages(self, session_id: str) -> list[Message]:
        with self._lock:
            self.get_session(session_id)
            return list(self.messages.get(session_id, []))

    def upsert_document(self, document: Document) -> Document:
        with self._lock:
            document.updated_at = now_utc()
            self.documents[document.id] = document
            return document

    def get_document(self, document_id: str) -> Document:
        with self._lock:
            try:
                return self.documents[document_id]
            except KeyError as exc:
                raise NotFoundError(f"document not found: {document_id}") from exc

    def list_documents(self) -> list[Document]:
        with self._lock:
            return sorted(self.documents.values(), key=lambda item: item.created_at, reverse=True)

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            self.get_document(document_id)
            del self.documents[document_id]
            self.chunks.pop(document_id, None)

    def replace_chunks(self, document_id: str, chunks: list[DocumentChunk]) -> None:
        with self._lock:
            self.get_document(document_id)
            self.chunks[document_id] = chunks

    def list_chunks(self, document_id: str) -> list[DocumentChunk]:
        with self._lock:
            self.get_document(document_id)
            return list(self.chunks.get(document_id, []))

    def all_chunks(self) -> list[DocumentChunk]:
        with self._lock:
            items: list[DocumentChunk] = []
            for chunks in self.chunks.values():
                items.extend(chunks)
            return items

    def create_feedback(self, feedback: Feedback) -> Feedback:
        with self._lock:
            self.get_session(feedback.session_id)
            self.feedback.append(feedback)
            return feedback

    def create_handoff(self, ticket: HandoffTicket) -> HandoffTicket:
        with self._lock:
            self.get_session(ticket.session_id)
            self.handoffs[ticket.id] = ticket
            self.update_session_status(ticket.session_id, "handoff")
            return ticket

    def list_handoffs(self) -> list[HandoffTicket]:
        with self._lock:
            return sorted(self.handoffs.values(), key=lambda item: item.created_at, reverse=True)
