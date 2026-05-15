from app.chat.handoff import HandoffPolicy
from app.rag.retriever import SearchResult
from app.storage.models import DocumentChunk


def test_handoff_when_user_requests_human() -> None:
    policy = HandoffPolicy(min_confidence=0.3)

    decision = policy.should_handoff("please get me a human agent", [])

    assert decision.should_handoff is True
    assert decision.reason == "user_requested_human"


def test_handoff_when_no_context() -> None:
    policy = HandoffPolicy(min_confidence=0.3)

    decision = policy.should_handoff("what is the warranty?", [])

    assert decision.should_handoff is True
    assert decision.reason == "no_retrieval_context"


def test_no_handoff_with_sufficient_context() -> None:
    policy = HandoffPolicy(min_confidence=0.3)
    chunk = DocumentChunk("doc", 0, "Warranty is one year.", {}, [1.0])

    decision = policy.should_handoff("what is the warranty?", [SearchResult(chunk, 0.8)])

    assert decision.should_handoff is False
    assert decision.confidence == 0.8
