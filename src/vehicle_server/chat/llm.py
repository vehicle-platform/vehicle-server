"""Client of the local OpenAI-compatible LLM server (llama.cpp `llama-server`, D-121)."""

from __future__ import annotations

from typing import Any, Protocol

import httpx


class LlmError(RuntimeError):
    """The LLM server is unreachable, timed out or answered nonsense (message is safe to log)."""


class Llm(Protocol):
    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 300,
    ) -> str: ...

    async def aclose(self) -> None: ...


class OpenAiCompatLlm:
    """`POST {base_url}/chat/completions`; `schema` asks for JSON-schema constrained output."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 300,
    ) -> str:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "tool_choice", "strict": True, "schema": schema},
            }
        try:
            response = await self._client.post(self._url, json=body)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except httpx.HTTPError as exc:
            raise LlmError(f"LLM request failed: {type(exc).__name__}") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise LlmError("LLM answered with an unexpected body") from None
        if not isinstance(content, str) or not content.strip():
            raise LlmError("LLM answered with an empty message")
        return content.strip()

    async def aclose(self) -> None:
        await self._client.aclose()
