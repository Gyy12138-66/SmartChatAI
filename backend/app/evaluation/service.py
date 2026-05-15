from __future__ import annotations

from app.storage.in_memory import InMemoryStore
from app.storage.models import Feedback


class EvaluationService:
    def __init__(self, store: InMemoryStore) -> None:
        self.store = store

    def submit_feedback(
        self,
        session_id: str,
        rating: str,
        message_id: str | None = None,
        comment: str | None = None,
    ) -> Feedback:
        normalized = rating.strip().lower()
        if normalized not in {"positive", "negative", "neutral"}:
            raise ValueError("rating must be positive, negative, or neutral")
        return self.store.create_feedback(
            Feedback(
                session_id=session_id,
                message_id=message_id,
                rating=normalized,
                comment=comment,
            )
        )
