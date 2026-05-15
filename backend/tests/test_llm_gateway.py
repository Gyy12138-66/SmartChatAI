import asyncio
import json

import httpx
import pytest

from app.llm_gateway.client import ModelGatewayError, OpenAICompatibleModelClient
from app.llm_gateway.types import ChatMessage


def test_openai_compatible_client_parses_completion() -> None:
    asyncio.run(_assert_openai_compatible_client_parses_completion())


async def _assert_openai_compatible_client_parses_completion() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "Answer from provider"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://provider.test/v1",
            api_key="token",
            model="model",
            http_client=http_client,
        )
        completion = await client.chat([ChatMessage(role="user", content="hello")])

    assert completion.content == "Answer from provider"


def test_openai_compatible_client_raises_gateway_error() -> None:
    asyncio.run(_assert_openai_compatible_client_raises_gateway_error())


async def _assert_openai_compatible_client_raises_gateway_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "bad"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://provider.test/v1",
            api_key="token",
            model="model",
            http_client=http_client,
        )
        with pytest.raises(ModelGatewayError):
            await client.chat([ChatMessage(role="user", content="hello")])


def test_openai_compatible_client_streams_tokens() -> None:
    asyncio.run(_assert_openai_compatible_client_streams_tokens())


async def _assert_openai_compatible_client_streams_tokens() -> None:
    event = {"choices": [{"delta": {"content": "Hi"}}]}
    content = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content.encode("utf-8"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://provider.test/v1",
            api_key="token",
            model="model",
            http_client=http_client,
        )
        stream = await client.chat([ChatMessage(role="user", content="hello")], stream=True)
        tokens = [token async for token in stream]

    assert tokens == ["Hi"]
