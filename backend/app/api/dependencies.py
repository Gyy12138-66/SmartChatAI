from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.chat.service import ChatService
from app.evaluation.service import EvaluationService
from app.rag.service import KnowledgeService
from app.storage.in_memory import InMemoryStore


@dataclass
class Services:
    store: InMemoryStore
    chat: ChatService
    knowledge: KnowledgeService
    evaluation: EvaluationService


def get_services(request: Request) -> Services:
    return request.app.state.services
