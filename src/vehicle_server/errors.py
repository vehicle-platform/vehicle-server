"""Error bodies as OpenAPI documents them.

Every handler raises `HTTPException(status, detail="<message>")`, so the body is
`{"detail": "<message>"}` (`ErrorDetail`). The one exception is FastAPI's own request
validation (query, path, JSON body), whose 422 body is `{"detail": [{loc, msg, type, ...}]}`
(`ValidationErrorDetail`). A 422 raised by a handler is a string, so a documented 422 is one
of the two. Documentation only: nothing here changes a status code or a body.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

_RETRY_AFTER = {
    "Retry-After": {
        "description": "Seconds to wait before the next attempt.",
        "schema": {"type": "integer", "minimum": 1},
    }
}

_DESCRIPTIONS = {
    400: "request body could not be parsed",
    401: "missing or invalid bearer token",
    403: "the token is not allowed to do this",
    404: "unknown or out-of-scope resource",
    409: "conflicts with stored state",
    413: "upload too large",
    422: "validation error",
    429: "rate limited",
    502: "the LLM provider failed (no upstream text is returned)",
    503: "no token source configured, or the feature is disabled",
}


class ErrorDetail(BaseModel):
    """Body of every error raised by a handler or the auth dependency."""

    detail: str


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str
    input: Any = None
    ctx: dict[str, Any] | None = None


class ValidationErrorDetail(BaseModel):
    """Body of a 422 produced by FastAPI's request validation."""

    detail: list[ValidationIssue]


def error_responses(*statuses: int, handler_422: bool = False) -> dict[int | str, dict[str, Any]]:
    """The `responses=` mapping documenting `statuses` with the shared error models.

    A 422 is FastAPI's validation body; with `handler_422` the handler can also raise one with
    a string detail, so the body is either shape.
    """
    out: dict[int | str, dict[str, Any]] = {}
    for status in statuses:
        entry: dict[str, Any] = {
            "description": _DESCRIPTIONS[status],
            "model": ErrorDetail,
        }
        if status == 422:
            entry["model"] = (
                ErrorDetail | ValidationErrorDetail if handler_422 else (ValidationErrorDetail)
            )
        if status == 429:
            entry["headers"] = _RETRY_AFTER
        out[status] = entry
    return out


# Added by the auth dependency to every protected route.
AUTHED = (401, 503)
