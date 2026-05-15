from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
from typing import Protocol, overload

import httpx

from app.llm_gateway.types import ChatCompletion, ChatMessage


class ModelGatewayError(RuntimeError):
    pass


class ModelClient(Protocol):
    @overload
    async def chat(
        self,
        messages: list[ChatMessage],
        stream: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> ChatCompletion:
        pass

    @overload
    async def chat(
        self,
        messages: list[ChatMessage],
        stream: bool,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> AsyncIterator[str]:
        pass


@dataclass
class OpenAICompatibleModelClient:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: int = 30
    http_client: httpx.AsyncClient | None = None

    async def chat(
        self,
        messages: list[ChatMessage],
        stream: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> ChatCompletion | AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if stream:
            return self._stream_chat(payload)
        return await self._complete_chat(payload)

    async def _complete_chat(self, payload: dict) -> ChatCompletion:
        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
            choice = body.get("choices", [{}])[0]
            message = choice.get("message", {})
            return ChatCompletion(
                content=message.get("content", ""),
                finish_reason=choice.get("finish_reason", "stop"),
                raw=body,
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
            raise ModelGatewayError(f"model provider failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

    async def _stream_chat(self, payload: dict) -> AsyncIterator[str]:
        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            async with client.stream(
                "POST",
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    token = delta.get("content")
                    if token:
                        yield token
        except httpx.HTTPError as exc:
            raise ModelGatewayError(f"model provider stream failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()


class LocalHeuristicModelClient:
    async def chat(
        self,
        messages: list[ChatMessage],
        stream: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> ChatCompletion | AsyncIterator[str]:
        answer = _make_answer(messages)
        if stream:
            return _stream_text(answer)
        return ChatCompletion(content=answer)


async def _stream_text(text: str) -> AsyncIterator[str]:
    for word in text.split(" "):
        yield f"{word} "


def _make_answer(messages: list[ChatMessage]) -> str:
    system_context = "\n".join(message.content for message in messages if message.role == "system")
    user_message = next((message.content for message in reversed(messages) if message.role == "user"), "")
    context = _extract_context(system_context)
    if not context:
        return (
            "I do not have enough verified knowledge base context to answer this safely. "
            "A human agent should review this request."
        )

    first_context_line = next((line.strip() for line in context.splitlines() if line.strip()), "")
    return (
        "Based on the available knowledge base, the most relevant guidance is: "
        f"{first_context_line} "
        f"For your question, '{user_message[:120]}', please verify the cited source if this "
        "involves account-specific commitments."
    )


def _extract_context(system_context: str) -> str:
    marker = "Knowledge base context:"
    if marker not in system_context:
        return ""
    return system_context.split(marker, 1)[1].strip()
