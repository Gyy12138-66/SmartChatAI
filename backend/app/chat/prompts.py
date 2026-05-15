from __future__ import annotations

from app.rag.retriever import SearchResult
from app.storage.models import Message


SYSTEM_POLICY = """You are an automated customer service assistant.
Answer only from the supplied knowledge base context.
If the context does not support an answer, say the request needs human review.
Do not invent policy, pricing, account status, refunds, or delivery commitments.
Keep answers concise and cite the source snippets implicitly."""


def build_chat_messages(
    query: str,
    history: list[Message],
    retrieved: list[SearchResult],
    document_titles: dict[str, str],
) -> list[dict[str, str]]:
    context = _format_context(retrieved, document_titles)
    system = f"{SYSTEM_POLICY}\n\nKnowledge base context:\n{context}"
    recent = history[-8:]
    messages = [{"role": "system", "content": system}]
    for item in recent:
        if item.role in {"user", "assistant"}:
            messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": query})
    return messages


def _format_context(retrieved: list[SearchResult], document_titles: dict[str, str]) -> str:
    if not retrieved:
        return ""
    lines: list[str] = []
    for index, result in enumerate(retrieved, start=1):
        title = document_titles.get(result.chunk.document_id, "unknown")
        lines.append(
            f"[{index}] {title} score={result.score:.3f}\n"
            f"{result.chunk.content.strip()}"
        )
    return "\n\n".join(lines)
