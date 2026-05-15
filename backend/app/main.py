from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, chat, health
from app.api.dependencies import Services
from app.chat.handoff import HandoffPolicy
from app.chat.service import ChatService
from app.core.config import get_settings
from app.evaluation.service import EvaluationService
from app.llm_gateway.factory import build_model_client
from app.rag.embeddings import HashingEmbeddingClient
from app.rag.retriever import InMemoryVectorStore, Retriever
from app.rag.service import KnowledgeService
from app.storage.in_memory import InMemoryStore


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Customer Service RAG API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store = InMemoryStore()
    embedding_client = HashingEmbeddingClient(settings.embedding_dimensions)
    vector_store = InMemoryVectorStore()
    retriever = Retriever(embedding_client, vector_store)
    model_client = build_model_client(settings)
    handoff_policy = HandoffPolicy(settings.handoff_min_confidence)
    knowledge_service = KnowledgeService(store, vector_store, embedding_client, settings)
    chat_service = ChatService(store, retriever, model_client, handoff_policy, settings)
    evaluation_service = EvaluationService(store)

    app.state.services = Services(
        store=store,
        chat=chat_service,
        knowledge=knowledge_service,
        evaluation=evaluation_service,
    )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(admin.router)
    return app
