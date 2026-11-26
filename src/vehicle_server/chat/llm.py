"""Client of an OpenAI-compatible chat server: the local llama.cpp `llama-server` (D-121) and,
with a base URL and a bearer key, any OpenAI-compatible distributor (D-124)."""

from __future__ import annotations

import math
from contextvars import ContextVar
from typing import Any, Protocol

import httpx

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


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _nonneg_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval) and fval >= 0.0:
            return fval
    return None


def _extract_timings(data: Any) -> LlmTimings | None:
    """Parse llama-server's `timings` block; absent or malformed fields return None."""
    raw = data.get("timings") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return None
    prompt_n = _nonneg_int(raw.get("prompt_n"))
    cache_n = _nonneg_int(raw.get("cache_n"))
    prompt_ms = _nonneg_float(raw.get("prompt_ms"))
    predicted_ms = _nonneg_float(raw.get("predicted_ms"))
    if prompt_n is None or cache_n is None or prompt_ms is None or predicted_ms is None:
        return None
    return LlmTimings(
        prompt_n=prompt_n,
        cache_n=cache_n,
        prompt_ms=prompt_ms,
        predicted_ms=predicted_ms,
    )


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
    `response_format`; the lowest mode that worked is remembered. The caller validates the JSON.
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

    async def _post_with_mode(
        self, body: dict[str, Any], schema: dict[str, Any] | None
    ) -> httpx.Response:
        if schema is None:
            return await self._post(body)
        while True:
            fmt = _response_format(_MODES[self._mode], schema)
            response = await self._post(body if fmt is None else {**body, "response_format": fmt})
            if response.status_code in _REJECTED and self._mode < len(_MODES) - 1:
                self._mode += 1
                continue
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
