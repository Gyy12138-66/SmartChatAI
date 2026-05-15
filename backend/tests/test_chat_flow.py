import asyncio
from pathlib import Path

import pytest

from app.chat.handoff import HandoffPolicy
from app.chat.service import ChatService
from app.core.config import Settings
from app.evaluation.service import EvaluationService
from app.llm_gateway.client import LocalHeuristicModelClient
from app.rag.embeddings import HashingEmbeddingClient
from app.rag.retriever import InMemoryVectorStore, Retriever
from app.rag.service import KnowledgeService
from app.storage.in_memory import InMemoryStore


def test_chat_flow_answers_with_citations(tmp_path: Path) -> None:
    asyncio.run(_assert_chat_flow_answers_with_citations(tmp_path))


async def _assert_chat_flow_answers_with_citations(tmp_path: Path) -> None:
    services = build_services(tmp_path)
    document = await services["knowledge"].ingest_upload(
        "faq.md",
        "text/markdown",
        b"Shipping policy\n\nOrders ship within two business days and include tracking.",
    )
    assert document.status == "ready"
    session = services["chat"].create_session()

    response = await services["chat"].send_user_message(session.id, "How does shipping tracking work?")

    assert response.handoff is False
    assert response.citations
    assert response.citations[0].title == "faq.md"
    assert "knowledge base" in response.assistant_message.content


def test_chat_flow_routes_unknown_questions_to_human(tmp_path: Path) -> None:
    asyncio.run(_assert_chat_flow_routes_unknown_questions_to_human(tmp_path))


async def _assert_chat_flow_routes_unknown_questions_to_human(tmp_path: Path) -> None:
    services = build_services(tmp_path)
    session = services["chat"].create_session()

    response = await services["chat"].send_user_message(session.id, "What is my invoice status?")

    assert response.handoff is True
    assert response.handoff_reason == "no_retrieval_context"


def test_evaluation_rejects_invalid_rating(tmp_path: Path) -> None:
    services = build_services(tmp_path)
    session = services["chat"].create_session()

    with pytest.raises(ValueError):
        services["evaluation"].submit_feedback(session.id, "great")


def build_services(tmp_path: Path):
    settings = Settings(
        app_env="test",
        cors_origins=[],
        model_base_url="https://provider.test/v1",
        model_api_key=None,
        model_name="model",
        model_timeout_seconds=30,
        embedding_base_url="https://provider.test/v1",
        embedding_api_key=None,
        embedding_model="embedding",
        embedding_dimensions=128,
        upload_dir=str(tmp_path),
        rag_top_k=5,
        rag_min_score=0.05,
        rag_chunk_size=180,
        rag_chunk_overlap=20,
        handoff_min_confidence=0.05,
    )
    store = InMemoryStore()
    embeddings = HashingEmbeddingClient(settings.embedding_dimensions)
    vector_store = InMemoryVectorStore()
    retriever = Retriever(embeddings, vector_store)
    knowledge = KnowledgeService(store, vector_store, embeddings, settings)
    chat = ChatService(
        store,
        retriever,
        LocalHeuristicModelClient(),
        HandoffPolicy(settings.handoff_min_confidence),
        settings,
    )
    return {
        "store": store,
        "knowledge": knowledge,
        "chat": chat,
        "evaluation": EvaluationService(store),
    }
