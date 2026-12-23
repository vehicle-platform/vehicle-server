"""Client of an OpenAI-compatible chat server: the local llama.cpp `llama-server` (D-121) and,
with a base URL and a bearer key, any OpenAI-compatible distributor (D-124)."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextvars import ContextVar
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from vehicle_server.chat.models import LlmTimings
from vehicle_server.chat.providers.base import ModelInfo, ProviderError

# Kept as the historic name: the LLM transport and the providers raise the same error.
LlmError = ProviderError

MAX_MODELS = 500
# Statuses an endpoint answers when it does not know a `response_format` kind.
_REJECTED = frozenset({400, 404, 415, 422})
# Constraint ladder: JSON schema, then plain JSON mode, then nothing (the planner validates).
_MODES = ("json_schema", "json_object", "none")


# The `model` field of the last OpenAI-compatible reply in this task's context (D-127 item 1).
# A ContextVar, not an attribute: one client serves concurrent requests.
REPORTED_MODEL: ContextVar[str | None] = ContextVar("reported_model", default=None)
# Per-request list collecting llama-server `timings` objects across LLM calls in one turn (T72).
REPORTED_TIMINGS: ContextVar[list[LlmTimings] | None] = ContextVar("reported_timings", default=None)
MAX_REPORTED_MODEL_CHARS = 200


def _reported_model(data: Any) -> str | None:
    value = data.get("model") if isinstance(data, dict) else None
    if isinstance(value, str) and value.strip() and len(value) <= MAX_REPORTED_MODEL_CHARS:
        return value.strip()
    return None


def _extract_timings(data: Any) -> LlmTimings | None:
    """Parse llama-server's `timings` block; absent, partial or malformed -> None."""
    raw = data.get("timings") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return None
    fields = ("prompt_n", "cache_n", "prompt_ms", "predicted_ms")
    payload: dict[str, Any] = {k: raw.get(k) for k in fields}
    if "predicted_n" in raw and raw["predicted_n"] is not None:
        payload["predicted_n"] = raw["predicted_n"]
    try:
        return LlmTimings.model_validate(payload)
    except ValidationError:
        return None


class Llm(Protocol):
    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 300,
    ) -> str: ...

    async def aclose(self) -> None: ...


def _response_format(mode: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {"name": "tool_choice", "strict": True, "schema": schema},
        }
    if mode == "json_object":
        return {"type": "json_object"}
    return None


def _kind_of(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return "auth"
        return "rate_limit" if status == 429 else "upstream"
    return "network"


class OpenAiCompatLlm:
    """`POST {base_url}/chat/completions`; `schema` asks for JSON-schema constrained output.

    An endpoint that rejects `json_schema` is retried with `json_object`, then without any
    `response_format`; the first mode that worked is remembered. A request rejected in every
    mode (too long for the context, say) changes nothing. The caller validates the JSON.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
        cache_prompt: bool = False,
    ) -> None:
        """`cache_prompt`: send llama.cpp's `cache_prompt` flag (reuse the KV cache of the
        common prompt prefix). Only for a llama-server; other endpoints may reject the field."""
        self._cache_prompt = cache_prompt
        self._base = base_url.rstrip("/")
        self._model = model
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._mode = 0

    @property
    def is_llama_server(self) -> bool:
        """True for the local llama.cpp server: the client was built with its `cache_prompt`
        flag, which only a llama-server accepts (also enables the T59 tool grammar)."""
        return self._cache_prompt

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        response = await self._client.post(
            self._base + "/chat/completions", json=body, headers=self._headers
        )
        return response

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
        if self._cache_prompt:
            body["cache_prompt"] = True
        try:
            response = await self._post_with_mode(body, schema)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            REPORTED_MODEL.set(_reported_model(data))
            timings = _extract_timings(data)
            if timings is not None:
                bucket = REPORTED_TIMINGS.get()
                if bucket is not None:
                    bucket.append(timings)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"LLM request failed: {type(exc).__name__}", _kind_of(exc)
            ) from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("LLM answered with an unexpected body", "bad_response") from None
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("LLM answered with an empty message", "bad_response")
        return content.strip()

    async def stream_complete(
        self, messages: list[dict[str, str]], *, max_tokens: int = 300
    ) -> AsyncGenerator[str, None]:
        """Text deltas of a `"stream": true` completion (T80): SSE `data:` lines, the text in
        `choices[0].delta.content`, ended by `[DONE]`. Same error mapping as `complete`; an
        `error` event in the stream is a failure too, never the end of a complete answer."""
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self._cache_prompt:
            body["cache_prompt"] = True
        seen = False
        try:
            async with self._client.stream(
                "POST", self._base + "/chat/completions", json=body, headers=self._headers
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if isinstance(data, dict) and data.get("error"):
                        raise ProviderError("LLM stream ended with an error", "upstream")
                    model = _reported_model(data)
                    if model is not None:
                        REPORTED_MODEL.set(model)
                    timings = _extract_timings(data)
                    if timings is not None:
                        bucket = REPORTED_TIMINGS.get()
                        if bucket is not None:
                            bucket.append(timings)
                    choices = data.get("choices") if isinstance(data, dict) else None
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}).get("content")
                    if isinstance(delta, str) and delta:
                        seen = True
                        yield delta
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"LLM request failed: {type(exc).__name__}", _kind_of(exc)
            ) from None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("LLM answered with an unexpected body", "bad_response") from None
        if not seen:
            raise ProviderError("LLM answered with an empty message", "bad_response")

    async def _post_with_mode(
        self, body: dict[str, Any], schema: dict[str, Any] | None
    ) -> httpx.Response:
        if schema is None:
            return await self._post(body)
        mode = self._mode
        while True:
            fmt = _response_format(_MODES[mode], schema)
            response = await self._post(body if fmt is None else {**body, "response_format": fmt})
            if response.status_code in _REJECTED and mode < len(_MODES) - 1:
                mode += 1
                continue
            if response.is_success:
                self._mode = mode
            return response

    async def list_models(self) -> list[ModelInfo]:
        try:
            response = await self._client.get(self._base + "/models", headers=self._headers)
            response.raise_for_status()
            rows = response.json()["data"]
            ids = [str(row["id"]) for row in rows if isinstance(row, dict) and "id" in row]
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"models request failed: {type(exc).__name__}", _kind_of(exc)
            ) from None
        except (ValueError, KeyError, TypeError):
            raise ProviderError("models answered with an unexpected body", "bad_response") from None
        return [ModelInfo(id=i, label=i) for i in ids[:MAX_MODELS]]

    async def aclose(self) -> None:
        await self._client.aclose()
