"""FastAPI application: session ingestion + read API.

Bearer token auth guards every endpoint except GET /health: VEHICLE_API_TOKEN (operator)
and/or one token per device from VEHICLE_DEVICE_TOKENS_FILE (D-077), or a user session
token from /auth/login (D-122, accounts.py; read-only, scoped to the user's vehicles).
GET /ws/live (WebSocket) checks the same token in its first "hello" message
(vehicle_server.stream); VEHICLE_LIVE_SOURCE picks its producer ("none" or "mock").
If neither token source is configured, protected endpoints return 503 (the API does
not silently run open).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import tempfile
from collections.abc import Container
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.datastructures import UploadFile
from starlette.staticfiles import StaticFiles
from starlette.types import Message

from vehicle_server import (
    __version__,
    accounts_api,
    alerts_api,
    app_releases_api,
    assistant_api,
    bringup,
    conversations_api,
    faults,
    gps_track,
    index,
    kg,
    marks_api,
    mqtt_live,
    notifications_api,
    report,
    ride_summary,
    series,
    stream,
)
from vehicle_server.accounts import AccountStore
from vehicle_server.alerts.service import AlertService
from vehicle_server.auth import (
    auth_configured,
    can_read_all,
    can_upload,
    is_user,
    may_access,
    resolve_token,
    username_of,
)
from vehicle_server.chat import chat_available, redact
from vehicle_server.chat import session as chat_session
from vehicle_server.chat.models import ChatRequest, ChatResponse
from vehicle_server.chat.ratelimit import SlidingWindowLimiter
from vehicle_server.chat.store import ChatStore
from vehicle_server.config import Settings, load_settings
from vehicle_server.decode import ContractError
from vehicle_server.defs import defs_version
from vehicle_server.errors import AUTHED, error_responses
from vehicle_server.ingest import (
    SESSION_ID_RE,
    InvalidSessionError,
    SessionConflictError,
    ingest_path,
)
from vehicle_server.position import is_position_name
from vehicle_server.secretbox import SecretKeyError, load_secretbox

_UPLOAD_CHUNK_BYTES = 1024 * 1024


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


SettingsDep = Annotated[Settings, Depends(get_settings)]


def require_token(request: Request, settings: SettingsDep) -> str:
    """Returns the resolved caller: "operator" or a device id (also stored on the request)."""
    accounts: AccountStore = request.app.state.accounts
    if not auth_configured(settings.api_token, settings.device_tokens, accounts.has_users()):
        raise HTTPException(
            status_code=503,
            detail="neither VEHICLE_API_TOKEN nor VEHICLE_DEVICE_TOKENS_FILE is configured",
        )
    scheme, _, presented = request.headers.get("authorization", "").partition(" ")
    caller = (
        resolve_token(
            presented, settings.api_token, settings.device_tokens, accounts.user_from_token
        )
        if scheme == "Bearer"
        else None
    )
    if caller is None:
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")
    request.state.caller = caller
    # A user reads only the devices bound to its vehicles (D-122); empty for other callers.
    request.state.user_devices = (
        accounts.devices_of(username_of(caller)) if is_user(caller) else frozenset()
    )
    return caller


AuthDep = Depends(require_token)

# Multipart framing overhead allowed on top of VEHICLE_MAX_UPLOAD_MB when the Content-Length
# header is checked before the body is read.
_MULTIPART_SLACK_BYTES = 64 * 1024


def _too_large(settings: Settings) -> HTTPException:
    return HTTPException(
        status_code=413, detail=f"upload exceeds VEHICLE_MAX_UPLOAD_MB={settings.max_upload_mb}"
    )


def _limited(request: Request, settings: Settings) -> Request:
    """The request with its body cut off at the upload limit: a chunked upload declares no
    Content-Length, and the form parser would spool all of it to disk."""
    limit = settings.max_upload_bytes + _MULTIPART_SLACK_BYTES
    total = 0

    async def receive() -> Message:
        nonlocal total
        message = await request.receive()
        total += len(message.get("body", b""))
        if total > limit:
            raise _too_large(settings)
        return message

    return Request(request.scope, receive)


def _unknown_session(session_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"unknown session: {session_id}")


def _check_session_access(
    session_id: str, settings: Settings, caller: str, user_devices: frozenset[str] = frozenset()
) -> None:
    """Least privilege (audit A-2): a device token reads only the sessions it uploaded.

    The operator and `reader` devices read everything. Anything else gets the same 404 as an
    unknown id, so a device cannot probe which ids exist.
    """
    if can_read_all(caller, settings.reader_ids):
        return
    row = (
        index.get_session(settings.index_db_path, session_id)
        if SESSION_ID_RE.match(session_id)
        else None
    )
    if row is None or not may_access(caller, row.device_id, settings.reader_ids, user_devices):
        raise _unknown_session(session_id)


def resolve_session(
    session_id: str, request: Request, settings: SettingsDep, caller: str = AuthDep
) -> Path:
    """Validate the id, enforce device scope and return the existing session directory.

    Unknown, malformed and foreign ids all give the same 404.
    """
    _check_session_access(session_id, settings, caller, request.state.user_devices)
    session_dir = settings.sessions_dir / session_id
    if not SESSION_ID_RE.match(session_id) or not session_dir.is_dir():
        raise _unknown_session(session_id)
    return session_dir


log = logging.getLogger(__name__)
SessionDirDep = Annotated[Path, Depends(resolve_session)]


def _parse_signal_names(
    signals: str | None, available: Container[str], *, error_status: int
) -> list[str] | None:
    """Split a comma-separated `signals` query into unique names, all of which must exist."""
    if signals is None:
        return None
    names = list(dict.fromkeys(n.strip() for n in signals.split(",") if n.strip()))
    bad = [n for n in names if n not in available]
    if bad or not names:
        raise HTTPException(
            status_code=error_status,
            detail=f"unknown or unavailable series: {', '.join(bad) or '(empty list)'}",
        )
    return names


def _visible_rows(request: Request, settings: Settings) -> list[index.SessionIndexRow]:
    """Index rows the caller may read: all for the operator/readers, own uploads otherwise."""
    rows = index.list_sessions(settings.index_db_path)
    caller = request.state.caller
    if can_read_all(caller, settings.reader_ids):
        return rows
    if is_user(caller):
        return [row for row in rows if row.device_id in request.state.user_devices]
    return [row for row in rows if row.device_id == caller]


def _warm_summary(settings: Settings) -> None:
    """Reads the newest ride's summary once so the first rider question after a start does not
    pay the import and parquet cold cost (it can exceed vehicle-mcp's 10 s client timeout on a
    busy small machine). Best effort: any failure is ignored."""
    try:
        rows = index.list_sessions(settings.index_db_path)
        if rows:
            newest = max(rows, key=lambda r: r.created_utc or "")
            ride_summary.load_ride_summary(
                settings.sessions_dir / newest.session_id, newest.session_id
            )
    except Exception:  # noqa: BLE001 - warm-up only
        log.debug("summary warm-up skipped", exc_info=True)


def _bearer_token(request: Request) -> str:
    return request.headers.get("authorization", "").partition(" ")[2]


def create_app(
    settings: Settings | None = None,
    chat_service: Any = None,
    provider_factory: Any = None,
) -> FastAPI:
    """`chat_service` replaces the production ChatService (tests inject fakes, D-121);
    `provider_factory` replaces the builder of the users' providers (D-124)."""
    settings = settings or load_settings()
    if settings.chat_enabled and chat_service is None and chat_available():
        from vehicle_server.chat.wiring import build_chat_service  # lazy: needs the `chat` extra

        chat_service = build_chat_service(settings)
    chat_limiter = SlidingWindowLimiter(settings.chat_rate_per_min)
    mqtt_on = settings.mqtt_url is not None
    if mqtt_on and settings.live_source == "mock":
        raise ValueError("VEHICLE_MQTT_URL and VEHICLE_LIVE_SOURCE=mock cannot be combined")
    hub = stream.LiveHub(
        "mqtt" if mqtt_on else settings.live_source,
        mock_scenario=settings.live_mock_scenario,
        mock_device_id=settings.live_mock_device_id,
    )
    alert_service = AlertService(settings.notifications_db_path, hub)
    live_cache = mqtt_live.LiveCache()
    mqtt_factory = (
        mqtt_live.aiomqtt_factory(settings.mqtt_url, settings.mqtt_username, settings.mqtt_password)
        if settings.mqtt_url
        else None
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if chat_service is not None:
            warm = asyncio.create_task(asyncio.to_thread(_warm_summary, settings))
            app.state.warm_task = warm  # keep a reference until it finishes
        ingest = mqtt_live.LiveIngest(live_cache, hub)
        async with (
            alert_service.running(),
            stream.running_source(hub),
            mqtt_live.running_mqtt(mqtt_factory, ingest),
        ):
            yield
        if chat_service is not None:
            await chat_service.aclose()

    app = FastAPI(title="vehicle-server", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.accounts = AccountStore(settings.auth_db_path)
    app.state.chat_store = ChatStore(settings.chat_db_path)
    app.state.provider_factory = provider_factory or assistant_api.default_factory
    app.state.secretbox = None
    app.state.secret_reason = "cloud providers disabled: VEHICLE_SECRET_KEY_FILE is not set"
    if settings.secret_key_file is not None:
        try:
            app.state.secretbox = load_secretbox(settings.secret_key_file)
        except SecretKeyError as exc:
            app.state.secret_reason = f"cloud providers disabled: {exc}"
    app.state.live_hub = hub
    app.state.alert_service = alert_service
    app.state.live_cache = live_cache

    if settings.cors_origins:
        # Opt-in (VEHICLE_CORS_ORIGINS) for the analyzer in a browser on another origin. The
        # token travels in the Authorization header, so credentials (cookies) stay off.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
            allow_credentials=False,
        )

    app.include_router(accounts_api.build_router(require_token, settings))
    app.include_router(notifications_api.build_router(require_token, settings))
    app.include_router(app_releases_api.build_router(require_token, settings))
    app.include_router(alerts_api.build_router(require_token, settings))
    app.include_router(assistant_api.build_router(require_token, settings))
    app.include_router(conversations_api.build_router(require_token, settings))
    app.include_router(marks_api.build_router(require_token, resolve_session, settings))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/sessions",
        dependencies=[AuthDep],
        status_code=201,
        responses=error_responses(*AUTHED, 400, 403, 409, 413, 422, handler_422=True),
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["archive"],
                            "properties": {"archive": {"type": "string", "format": "binary"}},
                        }
                    }
                },
            }
        },
    )
    async def create_session(request: Request, settings: SettingsDep) -> JSONResponse:
        # No `UploadFile` parameter on purpose: FastAPI would parse (and spool to disk) the
        # multipart body before running the auth dependency. Here auth has already run, and
        # the body is read only after the cheap header checks below (audit A-3).
        if not can_upload(request.state.caller, settings.reader_ids):
            raise HTTPException(status_code=403, detail="this token may not upload sessions")
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit():
            if int(declared) > settings.max_upload_bytes + _MULTIPART_SLACK_BYTES:
                raise _too_large(settings)
        async with _limited(request, settings).form() as form:
            archive = form.get("archive")
            if not isinstance(archive, UploadFile):
                raise HTTPException(status_code=422, detail="multipart field 'archive' is required")
            with tempfile.TemporaryDirectory(prefix="vehicle-server-upload-") as tmp:
                tmp_zip = Path(tmp) / "upload.zip"
                total = 0
                with tmp_zip.open("wb") as out:
                    while chunk := await archive.read(_UPLOAD_CHUNK_BYTES):
                        total += len(chunk)
                        if total > settings.max_upload_bytes:
                            raise _too_large(settings)
                        out.write(chunk)

                try:
                    # Blocking work (unzip, parquet, derived signals): off the event loop so
                    # /ws/live heartbeats and other requests keep running (audit A-4).
                    result = await run_in_threadpool(
                        ingest_path, tmp_zip, settings, device_id=request.state.caller
                    )
                except (InvalidSessionError, ContractError) as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                except SessionConflictError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc

        status_code = 201 if result.created else 200
        return JSONResponse(status_code=status_code, content=result.report)

    @app.get("/sessions", dependencies=[AuthDep], responses=error_responses(*AUTHED))
    def list_sessions(request: Request, settings: SettingsDep) -> list[dict]:
        rows = _visible_rows(request, settings)
        return [index.as_dict(row) for row in rows]

    @app.get(
        "/sessions/{session_id}/report",
        dependencies=[AuthDep],
        # FastAPI adds a 422 for the path parameter; declared here so it uses the shared model.
        responses=error_responses(*AUTHED, 404, 422),
    )
    def get_session_report(session_id: str, session_dir: SessionDirDep, format: str = "json"):
        report_path = session_dir / "report.json"
        if not report_path.is_file():
            raise _unknown_session(session_id)

        report_dict = json.loads(report_path.read_text())
        if format == "text":
            return PlainTextResponse(report.render_text(report_dict))
        return JSONResponse(content=report_dict)

    @app.get(
        "/sessions/{session_id}/bringup",
        dependencies=[AuthDep],
        responses=error_responses(*AUTHED, 404, 422, handler_422=True),
    )
    def get_session_bringup(session_id: str, session_dir: SessionDirDep, gate: str | None = None):
        report_path = session_dir / "report.json"
        if not report_path.is_file():
            raise _unknown_session(session_id)
        if gate is None or gate.upper() not in bringup.GATES:
            raise HTTPException(
                status_code=422,
                detail=f"gate must be one of {', '.join(bringup.GATES)}, got {gate!r}",
            )

        result = bringup.check_gate(
            gate, json.loads(report_path.read_text()), bringup.load_inputs(session_dir)
        )
        return result.to_dict()

    @app.get(
        "/sessions/{session_id}/series",
        dependencies=[AuthDep],
        responses=error_responses(*AUTHED, 404, 422, handler_422=True),
    )
    def get_session_series(
        session_id: str,
        session_dir: SessionDirDep,
        signals: str | None = None,
        max_points: Annotated[
            int, Query(ge=series.MIN_MAX_POINTS, le=series.MAX_MAX_POINTS)
        ] = series.DEFAULT_MAX_POINTS,
        from_ms: int | None = None,
        to_ms: int | None = None,
    ) -> dict:

        stored = series.SessionSeries(session_dir)
        names = _parse_signal_names(signals, stored.index.names, error_status=422)
        return stored.response(session_id, names, max_points, from_ms, to_ms)

    @app.get(
        "/sessions/{session_id}/track",
        dependencies=[AuthDep],
        responses=error_responses(*AUTHED, 404, 422, handler_422=True),
    )
    def get_session_track(
        session_id: str,
        session_dir: SessionDirDep,
        max_points: Annotated[
            int, Query(ge=gps_track.MIN_MAX_POINTS, le=gps_track.MAX_MAX_POINTS)
        ] = gps_track.DEFAULT_MAX_POINTS,
        min_heading_speed_mps: Annotated[
            float, Query(ge=gps_track.MIN_HEADING_SPEED_MPS, le=gps_track.MAX_HEADING_SPEED_MPS)
        ] = gps_track.DEFAULT_MIN_HEADING_SPEED_MPS,
        color: str | None = None,
        from_ms: int | None = None,
        to_ms: int | None = None,
    ) -> dict:

        available = series.load_all(session_dir)
        speed = available.get("sensor.gps_ground_speed")
        heading = available.get("sensor.gps_heading")
        fix_type = available.get("sensor.gps_fix_type")
        if speed is None or heading is None or fix_type is None:
            raise HTTPException(status_code=404, detail="session has no GPS")

        if color is not None and (is_position_name(color) or color not in available):
            # Same status and wording as /stats for an unknown or position-looking name.
            raise HTTPException(status_code=404, detail=f"unknown or unavailable series: {color}")

        t0 = series.t0_of(available)
        lo = None if from_ms is None else t0 + from_ms
        hi = None if to_ms is None else t0 + to_ms
        speed_times, speed_values = series.window(speed.times, speed.values, lo, hi)
        try:
            track = gps_track.build_track(
                gps_track.TrackSeries(speed_times, speed_values),
                gps_track.TrackSeries(heading.times, heading.values),
                gps_track.TrackSeries(fix_type.times, fix_type.values),
                max_points=max_points,
                min_heading_speed_mps=min_heading_speed_mps,
            )
        except gps_track.TrackTooManyPoints as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not track.segments and from_ms is None and to_ms is None:
            raise HTTPException(status_code=404, detail="session has no GPS")

        color_series = available.get(color) if color is not None else None
        color_stale = gps_track.series_stale_after_ms(color) if color is not None else None
        segments: list[dict] = []
        for segment in track.segments:
            entry: dict[str, object] = {
                "t_ms": [t - t0 for t in segment.t_ms],
                "x_m": segment.x_m,
                "y_m": segment.y_m,
                "speed_mps": segment.speed_mps,
                "heading_deg": segment.heading_deg,
                "gap_before_ms": segment.gap_before_ms,
            }
            if color_series is not None:
                entry["color_v"] = gps_track.sample_series(
                    gps_track.TrackSeries(color_series.times, color_series.values),
                    segment.t_ms,
                    color_stale,
                )
            segments.append(entry)

        return {
            "session_id": session_id,
            "t0_device_ms": t0,
            "method": "dead_reckoning",
            "frame": "relative_enu_from_first_fix",
            "max_points": max_points,
            "points_total": track.points_total,
            "downsampled": track.downsampled,
            "path_length_m": track.path_length_m,
            "segments_total": track.segments_total,
            "excluded": track.excluded,
            "color": (
                {"name": color, "unit": color_series.unit}
                if color is not None and color_series is not None
                else None
            ),
            "segments": segments,
        }

    @app.get(
        "/sessions/{session_id}/summary",
        dependencies=[AuthDep],
        # FastAPI adds a 422 for the path parameter; declared here so it uses the shared model.
        responses=error_responses(*AUTHED, 404, 422),
    )
    def get_session_summary(session_id: str, session_dir: SessionDirDep) -> dict:
        try:
            return ride_summary.load_ride_summary(session_dir, session_id)
        except ride_summary.NoRideSummary as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(
        "/rides", dependencies=[AuthDep], responses=error_responses(*AUTHED, 422, handler_422=True)
    )
    def list_rides(
        request: Request,
        settings: SettingsDep,
        from_: str | None = Query(None, alias="from"),
        to: str | None = None,
        names: str | None = None,
    ) -> dict:
        try:
            selected = ride_summary.select_scalar_names(names)
            start = ride_summary.parse_utc_bound(from_, end=False) if from_ else None
            end = ride_summary.parse_utc_bound(to, end=True) if to else None
        except ride_summary.BadRideQuery as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        sessions: list[tuple[str, str | None, dict | None]] = []
        for row in _visible_rows(request, settings):
            session_dir = settings.sessions_dir / row.session_id
            sessions.append(
                (
                    row.session_id,
                    row.created_utc,
                    ride_summary.read_summary_block(session_dir),
                )
            )
        return ride_summary.build_rides(sessions, selected, start, end)

    async def _prepare_chat(body: ChatRequest, request: Request) -> JSONResponse | dict[str, Any]:
        """What `/chat` and `/chat/stream` share: the 503 / 429 gates, the conversation load and
        the provider wiring. A JSONResponse is the early answer; else the `answer()` kwargs plus
        the store entries `save` needs."""
        if not settings.chat_enabled or chat_service is None:
            return JSONResponse(status_code=503, content={"detail": "chat disabled"})
        token = _bearer_token(request)
        retry_after = chat_limiter.check(token)
        if retry_after is not None:
            return JSONResponse(
                status_code=429,
                content={"detail": "rate limited"},
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )
        caller = request.state.caller
        user = username_of(caller) if is_user(caller) else None
        if body.conversation_id is not None and user is None:
            raise HTTPException(status_code=403, detail="a user token is required")
        store: ChatStore = request.app.state.chat_store
        try:
            conv, carry = await run_in_threadpool(chat_session.load, store, user, body)
        except chat_session.UnknownConversationError:
            raise HTTPException(status_code=404, detail="unknown conversation") from None
        redact.IDENTIFIERS.set(frozenset(x for x in (caller, user) if x))
        redact.REMEMBER.set(set())
        primary, withheld, ref = assistant_api.chat_provider(request.app, settings, caller)
        researcher = assistant_api.chat_researcher(request.app, caller, primary)
        user_cloud_general, full_numbers = assistant_api.chat_general_prefs(request.app, caller)
        return {
            "store": store,
            "user": user,
            "conv": conv,
            "primary": primary,
            "kwargs": {
                "request": body,
                "token": token,
                "primary": primary,
                "withheld": withheld,
                "primary_ref": ref,
                "carry": carry,
                "researcher": researcher,
                "user_cloud_general": user_cloud_general,
                "full_numbers": full_numbers,
            },
        }

    @app.post(
        "/chat",
        dependencies=[AuthDep],
        tags=["chat"],
        response_model=ChatResponse,
        responses=error_responses(*AUTHED, 400, 403, 404, 422, 429),
    )
    async def chat(body: ChatRequest, request: Request) -> ChatResponse | JSONResponse:
        """Rider assistant (D-121): the local LLM only phrases a vehicle-mcp tool result."""
        prep = await _prepare_chat(body, request)
        if isinstance(prep, JSONResponse):
            return prep
        try:
            response = await chat_service.answer(**prep["kwargs"])
        finally:
            if prep["primary"] is not None:
                await prep["primary"].aclose()
        await run_in_threadpool(
            chat_session.save, prep["store"], prep["user"], prep["conv"], body, response
        )
        return response

    @app.post(
        "/chat/stream",
        dependencies=[AuthDep],
        tags=["chat"],
        response_class=StreamingResponse,
        responses={
            200: {
                "description": (
                    'Server-sent events (T80). `event: sentence`, data `{"text": str}`, once per '
                    "sentence of the LLM phrasing that passed the output filter (the exact "
                    "slice, original whitespace kept; speak it at once). Then one `event: done`, "
                    'data `{"response": <the /chat ChatResponse>, "replaced": bool, '
                    '"rest": str, "first_sentence_ms": int | null}`: when `replaced` is '
                    "false the final answer is the emitted sentences followed by `rest`; when "
                    "true (a later check rejected the text and the template answered) drop "
                    "what was queued and speak `rest`, the whole answer. A template, memory "
                    "or general answer emits no sentence. An unexpected failure ends the "
                    'stream with `event: error`, data `{"detail": "chat failed"}`. '
                    "Failures before the stream starts (401, 403, 404, 422, 429, 503) are the "
                    "same JSON errors as `/chat`."
                ),
                "content": {"text/event-stream": {"schema": {"type": "string"}}},
            },
            **error_responses(*AUTHED, 400, 403, 404, 422, 429),
        },
    )
    async def chat_stream(body: ChatRequest, request: Request) -> Any:
        """`/chat` streamed sentence by sentence so the phone can start speaking early."""
        prep = await _prepare_chat(body, request)
        if isinstance(prep, JSONResponse):
            return prep
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        async def on_sentence(text: str) -> None:
            await queue.put(("sentence", {"text": text}))

        async def run() -> None:
            try:
                response = await chat_service.answer(**prep["kwargs"], on_sentence=on_sentence)
                await run_in_threadpool(
                    chat_session.save, prep["store"], prep["user"], prep["conv"], body, response
                )
                outcome = response.stream_outcome
                await queue.put(
                    (
                        "done",
                        {
                            "response": response.model_dump(mode="json"),
                            "replaced": outcome.replaced if outcome else False,
                            "rest": outcome.rest if outcome else response.answer,
                            "first_sentence_ms": outcome.first_sentence_ms if outcome else None,
                        },
                    )
                )
            except Exception:  # noqa: BLE001 - the client only learns that it failed
                logging.getLogger(__name__).exception("chat stream failed")
                await queue.put(("error", {"detail": "chat failed"}))
            finally:
                if prep["primary"] is not None:
                    await prep["primary"].aclose()
                await queue.put(None)

        task = asyncio.create_task(run())  # created here so it inherits the redact context

        async def events() -> Any:
            try:
                while (item := await queue.get()) is not None:
                    name, data = item
                    payload = json.dumps(data, ensure_ascii=False)
                    yield f"event: {name}\ndata: {payload}\n\n"
            finally:
                if not task.done():
                    task.cancel()  # the client went away: nothing is saved

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get(
        "/faults",
        dependencies=[AuthDep],
        tags=["faults"],
        responses=error_responses(*AUTHED, 422, handler_422=True),
    )
    def list_faults(subsystem: str | None = None, include_unconfirmed: bool = False) -> dict:
        if subsystem is not None and subsystem not in faults.subsystems():
            raise HTTPException(
                status_code=422,
                detail=f"unknown subsystem: {subsystem}; one of {faults.subsystems()}",
            )
        return {
            "defs_version": defs_version(),
            "vehicle": faults.VEHICLE,
            "entries": faults.list_entries(subsystem, include_unconfirmed),
        }

    @app.get(
        "/kg/related",
        dependencies=[AuthDep],
        tags=["faults"],
        responses=error_responses(*AUTHED, 404, 422, handler_422=True),
    )
    def kg_related(kind: str, id: str, depth: int = 1, limit: int = kg.DEFAULT_LIMIT) -> dict:
        """Neighbours of one defs node (T61): read-only, built from defs data only."""
        if kind not in kg.KINDS:
            raise HTTPException(status_code=422, detail=f"kind must be one of {list(kg.KINDS)}")
        try:
            out = kg.related(kg.graph(), kind, id, depth, limit)
        except kg.UnknownNode as exc:
            raise HTTPException(status_code=404, detail=f"unknown node: {exc}") from exc
        return {"defs_version": defs_version(), "vehicle": faults.VEHICLE, **out}

    @app.get(
        "/faults/{fault_id}",
        dependencies=[AuthDep],
        tags=["faults"],
        responses=error_responses(*AUTHED, 404, 422),
    )
    def get_fault(fault_id: str, include_unconfirmed: bool = False) -> dict:
        try:
            entry = faults.get_entry(fault_id, include_unconfirmed)
        except faults.UnconfirmedFault as exc:
            raise HTTPException(
                status_code=404,
                detail=f"fault {fault_id} is unconfirmed; pass include_unconfirmed=true",
            ) from exc
        if entry is None:
            raise HTTPException(status_code=404, detail=f"unknown fault: {fault_id}")
        return {"defs_version": defs_version(), "vehicle": faults.VEHICLE, "entry": entry}

    @app.get(
        "/sessions/{session_id}/stats",
        dependencies=[AuthDep],
        responses=error_responses(*AUTHED, 404, 422),
    )
    def get_session_stats(
        session_id: str,
        session_dir: SessionDirDep,
        signals: str | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> dict:

        stored = series.SessionSeries(session_dir)
        names = _parse_signal_names(signals, stored.index.names, error_status=404)
        return series.build_stats_response(
            session_id, stored.load(names), names, start_ms, end_ms, stored.index.t0
        )

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await stream.serve_client(
            websocket,
            hub,
            settings.api_token,
            settings.device_tokens,
            settings.reader_ids,
            app.state.accounts,
        )

    if settings.web_app_dir is not None and settings.web_app_dir.is_dir():
        # The Flutter web build (D-121 item 3). Static files hold no data; the app asks for
        # the token itself, so this mount carries no auth.
        app.mount("/app", StaticFiles(directory=settings.web_app_dir, html=True), name="web-app")

    return app


app = create_app()
