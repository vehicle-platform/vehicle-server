"""Request/response models of POST /chat (the HTTP contract the Flutter client uses)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from vehicle_server.ingest import SESSION_ID_RE

Source = Literal["llm", "template", "unsupported", "error"]
Locale = Literal["tr", "en"]


class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    session_id: str | None = Field(
        default=None, description="Session the question is about (optional)."
    )
    locale: Locale = "tr"

    @field_validator("session_id")
    @classmethod
    def _session_id_shape(cls, value: str | None) -> str | None:
        if value is not None and not SESSION_ID_RE.match(value):
            raise ValueError("session_id must look like YYYYMMDD-HHMMSS-xxxx")
        return value


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]


class ChatResponse(BaseModel):
    answer: str
    source: Source
    tool: ToolCall | None = None
    result: dict[str, Any] | list[Any] | str | None = Field(
        default=None, description="The raw tool result the numbers in the answer come from."
    )
    elapsed_ms: int
