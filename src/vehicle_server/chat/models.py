"""Request/response models of POST /chat (the HTTP contract the Flutter client uses)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from vehicle_server.i18n import DEFAULT_LOCALE, Locale
from vehicle_server.ingest import SESSION_ID_RE

Source = Literal["llm", "template", "unsupported", "error"]


class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    session_id: str | None = Field(
        default=None, description="Session the question is about (optional)."
    )
    locale: Locale = DEFAULT_LOCALE
    conversation_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{32}$",
        description="Continue this stored conversation (user tokens only; 404 if not yours).",
    )
    temporary: bool = Field(
        default=False,
        description="A temporary chat: nothing is stored and `conversation_id` stays null.",
    )

    @field_validator("session_id")
    @classmethod
    def _session_id_shape(cls, value: str | None) -> str | None:
        if value is not None and not SESSION_ID_RE.match(value):
            raise ValueError("session_id must look like YYYYMMDD-HHMMSS-xxxx")
        return value


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]


class ModelUsed(BaseModel):
    """The provider that phrased an answer (D-127 item 1), after any fallback."""

    provider_id: str = Field(description="Preset id of the provider, e.g. `local`, `anthropic`.")
    label: str = Field(description="Display name of the provider preset.")
    model: str | None = Field(
        default=None,
        description="Model id: the one the endpoint reported, else the configured one.",
    )


def sum_predicted(values: Iterable[object]) -> int | None:
    """Sum of the reported `predicted_n` counters; None when no call reported one.

    Shared by the service, the planner's tool-choice stats and the eval scoring, so the three
    never differ on what a missing counter means (ignored, and all missing stays None, not 0).
    """
    counts = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    return sum(counts) if counts else None


class LlmTimings(BaseModel):
    """Per-request llama.cpp timing counters summed across LLM calls in one turn (T72)."""

    prompt_n: int = Field(strict=True, ge=0, description="Uncached prompt tokens evaluated.")
    cache_n: int = Field(strict=True, ge=0, description="Prompt tokens reused from the KV cache.")
    prompt_ms: float = Field(
        strict=True,
        allow_inf_nan=False,
        ge=0.0,
        description="Prompt evaluation time in milliseconds (TTFT).",
    )
    predicted_ms: float = Field(
        strict=True,
        allow_inf_nan=False,
        ge=0.0,
        description="Token generation time in milliseconds.",
    )
    predicted_n: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        description="Completion tokens generated, when reported by the backend.",
    )


class ToolChoiceStats(BaseModel):
    """Telemetry of the LLM tool-choice call in one turn (T59); null when no LLM chose a tool."""

    outcome: Literal["ok", "none", "invalid", "error"]
    args_unchanged: bool | None = None
    fallback: bool = False
    latency_ms: float | None = Field(default=None, allow_inf_nan=False, ge=0.0)
    prompt_n: int | None = Field(default=None, strict=True, ge=0)
    cache_n: int | None = Field(default=None, strict=True, ge=0)
    predicted_n: int | None = Field(default=None, strict=True, ge=0)


class KnowledgeSource(BaseModel):
    """One cited passage of the knowledge library behind a knowledge answer."""

    id: str = Field(description="Fault id or `<document>#<section>` of the passage.")
    title: str
    snippet: str = Field(description="At most 200 characters of the passage.")
    score: float = Field(description="Fused retrieval score (higher is more relevant).")


class ChatResponse(BaseModel):
    answer: str
    source: Source
    model: ModelUsed | None = Field(
        default=None,
        description=(
            "The provider and model that phrased the answer after any fallback; null when a "
            "template, the keyword matcher or an error path answered (D-127 item 1)."
        ),
    )
    tool: ToolCall | None = None
    result: dict[str, Any] | list[Any] | str | None = Field(
        default=None, description="The raw tool result the numbers in the answer come from."
    )
    elapsed_ms: int
    timings: LlmTimings | None = Field(
        default=None,
        description=(
            "Aggregated llama-server prompt and generation timings when reported by the backend; "
            "null when no LLM call ran or the backend omitted timings (T72)."
        ),
    )
    tool_choice: ToolChoiceStats | None = Field(
        default=None,
        description=(
            "Telemetry of the LLM tool-choice step (argument validity, invalid/fallback, latency, "
            "tokens); null when a deterministic rule or symptom check handled routing (T59)."
        ),
    )
    conversation_id: str | None = Field(
        default=None, description="The stored conversation; null for a temporary chat."
    )
    cached: bool = Field(
        default=False,
        description=(
            "True when the LLM-phrased answer came from the per-user answer cache (T81): the "
            "tool still ran and the output filter checked the text against its current result; "
            "only the LLM call was skipped. `source` stays `llm`, `model` names the model that "
            "phrased the cached text."
        ),
    )
    sources: list[KnowledgeSource] = Field(
        default_factory=list,
        description=(
            "Passages of the knowledge library a knowledge answer is based on, best first, at "
            "most 3; empty for every other answer (additive field)."
        ),
    )
    chips: list[str] = Field(
        default_factory=list,
        description="2-4 follow-up suggestions generated from the tool that ran (D-128 item 5).",
    )
    # Internal, never serialized: what the conversation state is updated from.
    new_state: Any = Field(default=None, exclude=True)
    # Internal (T80): the `StreamOutcome` of a streamed answer, None otherwise.
    stream_outcome: Any = Field(default=None, exclude=True)
