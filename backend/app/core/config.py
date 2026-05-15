from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


def _get_list(name: str, default: list[str]) -> list[str]:
    value = os.getenv(name)
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_env: str
    cors_origins: list[str]
    model_base_url: str
    model_api_key: str | None
    model_name: str
    model_timeout_seconds: int
    embedding_base_url: str
    embedding_api_key: str | None
    embedding_model: str
    embedding_dimensions: int
    upload_dir: str
    rag_top_k: int
    rag_min_score: float
    rag_chunk_size: int
    rag_chunk_overlap: int
    handoff_min_confidence: float


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        cors_origins=_get_list(
            "CORS_ORIGINS",
            ["http://localhost:5173", "http://127.0.0.1:5173"],
        ),
        model_base_url=os.getenv("MODEL_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        model_api_key=_clean_secret(os.getenv("MODEL_API_KEY")),
        model_name=os.getenv("MODEL_NAME", "gpt-4.1-mini"),
        model_timeout_seconds=_get_int("MODEL_TIMEOUT_SECONDS", 30),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        embedding_api_key=_clean_secret(os.getenv("EMBEDDING_API_KEY")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_dimensions=_get_int("EMBEDDING_DIMENSIONS", 384),
        upload_dir=os.getenv("UPLOAD_DIR", "data/uploads"),
        rag_top_k=_get_int("RAG_TOP_K", 5),
        rag_min_score=_get_float("RAG_MIN_SCORE", 0.25),
        rag_chunk_size=_get_int("RAG_CHUNK_SIZE", 900),
        rag_chunk_overlap=_get_int("RAG_CHUNK_OVERLAP", 140),
        handoff_min_confidence=_get_float("HANDOFF_MIN_CONFIDENCE", 0.2),
    )


def _clean_secret(value: str | None) -> str | None:
    if not value or value.strip() in {"replace-me", "changeme", "none"}:
        return None
    return value.strip()
