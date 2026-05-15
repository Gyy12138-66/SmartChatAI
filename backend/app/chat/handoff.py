from __future__ import annotations

from dataclasses import dataclass

from app.rag.retriever import SearchResult


@dataclass(frozen=True)
class HandoffDecision:
    should_handoff: bool
    reason: str
    confidence: float


class HandoffPolicy:
    def __init__(self, min_confidence: float = 0.35) -> None:
        self.min_confidence = min_confidence

    def should_handoff(
        self,
        query: str,
        retrieved_chunks: list[SearchResult],
        model_output: str | None = None,
    ) -> HandoffDecision:
        lowered = query.lower()
        if any(term in lowered for term in _EXPLICIT_HUMAN_TERMS):
            return HandoffDecision(True, "user_requested_human", 1.0)
        if any(term in lowered for term in _SENSITIVE_TERMS):
            return HandoffDecision(True, "sensitive_request", 0.95)
        if not retrieved_chunks:
            return HandoffDecision(True, "no_retrieval_context", 0.0)

        confidence = max(result.score for result in retrieved_chunks)
        if confidence < self.min_confidence:
            return HandoffDecision(True, "low_retrieval_confidence", confidence)

        if model_output and any(term in model_output.lower() for term in _UNCERTAIN_OUTPUT_TERMS):
            return HandoffDecision(True, "model_uncertain", min(confidence, 0.2))

        return HandoffDecision(False, "sufficient_context", confidence)


_EXPLICIT_HUMAN_TERMS = {
    "human",
    "agent",
    "representative",
    "real person",
    "\u4eba\u5de5",
    "\u5ba2\u670d",
    "\u8f6c\u4eba\u5de5",
}

_SENSITIVE_TERMS = {
    "legal",
    "lawsuit",
    "lawyer",
    "medical",
    "diagnosis",
    "refund guarantee",
    "compensation",
    "chargeback",
    "\u6295\u8bc9",
    "\u8d54\u507f",
}

_UNCERTAIN_OUTPUT_TERMS = {
    "i do not know",
    "not enough",
    "cannot verify",
    "human agent should review",
}
