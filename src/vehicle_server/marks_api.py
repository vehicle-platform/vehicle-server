"""HTTP routes for ride event marks (G4-4, T68, proposed data model).

- `POST /marks`: create (201) or idempotently re-submit (200) a rider mark (409 on id conflict).
- `GET /rides/{ride_id}/marks`: list the caller's marks whose `t_utc` falls in that ride's window.
- `DELETE /marks/{mark_id}`: delete one of the caller's marks (404 for unknown or another user's).

No position fields are accepted (`extra="forbid"`, D-076).
No `from __future__ import annotations`: FastAPI resolves route annotations at definition time.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from vehicle_server import index, marks
from vehicle_server.config import Settings
from vehicle_server.errors import AUTHED, error_responses

# Typing needs literal values; `tests/test_marks.py` asserts they equal `marks.MARK_KINDS`.
MarkKind = Literal[
    "misfire",
    "noise",
    "vibration",
    "warning_light",
    "rough_road",
    "traffic",
    "other",
]


class MarkCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(
        default=None,
        pattern=marks.MARK_ID_RE.pattern,
        description="Optional client-generated id for offline deduplication.",
    )
    t_utc: StrictInt = Field(
        ge=0,
        le=marks.MAX_T_UTC_MS,
        description="Event timestamp in UTC epoch milliseconds.",
    )
    kind: MarkKind
    note: str | None = Field(
        default=None,
        description=f"Optional rider note (at most {marks.MAX_NOTE_CHARS} characters).",
    )

    @field_validator("note")
    @classmethod
    def _validate_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if len(cleaned) > marks.MAX_NOTE_CHARS:
            raise ValueError(f"note must be at most {marks.MAX_NOTE_CHARS} characters")
        return cleaned or None


class MarkOut(BaseModel):
    id: str
    t_utc: int
    kind: MarkKind
    note: str | None = None


class RideMarksOut(BaseModel):
    ride_id: str
    start_utc_ms: int | None
    end_utc_ms: int | None
    marks: list[MarkOut]


def build_router(
    require_token: Callable[..., str],
    resolve_ride_dir: Callable[..., Path],
    settings: Settings,
) -> APIRouter:
    router = APIRouter(tags=["marks"])

    @router.post(
        "/marks",
        status_code=201,
        response_model=MarkOut,
        responses={200: {"model": MarkOut}, **error_responses(*AUTHED, 400, 409, 422)},
    )
    def post_mark(body: MarkCreate, caller: str = Depends(require_token)) -> JSONResponse:
        try:
            saved, created = marks.create_mark(
                settings.index_db_path,
                caller,
                t_utc=body.t_utc,
                kind=body.kind,
                note=body.note,
                mark_id=body.id,
            )
        except marks.MarkConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return JSONResponse(status_code=201 if created else 200, content=saved.as_dict())

    @router.get(
        "/rides/{ride_id}/marks",
        response_model=RideMarksOut,
        responses=error_responses(*AUTHED, 404, 422),
    )
    def get_ride_marks(
        ride_id: str,
        request: Request,
        caller: str = Depends(require_token),
    ) -> dict[str, object]:
        session_dir = resolve_ride_dir(ride_id, request, settings, caller)
        row = index.get_session(settings.index_db_path, ride_id)
        window = marks.ride_window_ms(session_dir, row.created_utc if row else None)
        if window is None:
            return {
                "ride_id": ride_id,
                "start_utc_ms": None,
                "end_utc_ms": None,
                "marks": [],
            }
        start_ms, end_ms = window
        found = marks.list_marks_in_window(settings.index_db_path, caller, start_ms, end_ms)
        return {
            "ride_id": ride_id,
            "start_utc_ms": start_ms,
            "end_utc_ms": end_ms,
            "marks": [m.as_dict() for m in found],
        }

    @router.delete(
        "/marks/{mark_id}",
        status_code=204,
        response_class=Response,
        responses=error_responses(*AUTHED, 404, 422),
    )
    def delete_one_mark(mark_id: str, caller: str = Depends(require_token)) -> Response:
        if not marks.MARK_ID_RE.match(mark_id) or not marks.delete_mark(
            settings.index_db_path, caller, mark_id
        ):
            raise HTTPException(status_code=404, detail="unknown mark")
        return Response(status_code=204)

    return router
