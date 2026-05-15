from __future__ import annotations

from app.core.config import Settings
from app.llm_gateway.client import LocalHeuristicModelClient, ModelClient, OpenAICompatibleModelClient


def build_model_client(settings: Settings) -> ModelClient:
    if not settings.model_api_key:
        return LocalHeuristicModelClient()
    return OpenAICompatibleModelClient(
        base_url=settings.model_base_url,
        api_key=settings.model_api_key,
        model=settings.model_name,
        timeout_seconds=settings.model_timeout_seconds,
    )
