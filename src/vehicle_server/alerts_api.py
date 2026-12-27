"""`GET /alerts/stream`: the in-ride alert channel (D-129 item 4), Server-Sent Events.

Same auth and scope as the notifications (the operator and `reader` devices see every device,
a user the devices bound to its vehicles, D-122, a device token its own vehicle's devices).
Events (`event:` line, JSON `data:` line, `id:` = a per-connection counter):

- `alert`  a rule fired: {event, id (the stored notification id, null if the write failed),
  rule_id, class (P1|P2), severity (critical|warning), text, detail, value, unit, signal (the
  defs signal the rule watches, e.g. `did.COOLANT_TEMP`, so a client tints the right readout),
  device_id,
  ts (UTC ISO-8601, ms), speak (true for a P1 alert while under the per-ride cap), reason: null}
- `clear`  the same rule ended: same fields, `speak` false, `reason` recovered|gate|ride_end

A comment line `: heartbeat` is sent every HEARTBEAT_PERIOD_S (and one on connect) so proxies
and clients can tell a quiet stream from a dead one. The stream never replays: a client that
reconnects reads the missed alerts from `GET /notifications` (kind `anomaly`).

No `from __future__ import annotations`: FastAPI resolves the route annotations at definition.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from vehicle_server import i18n
from vehicle_server.accounts import AccountStore
from vehicle_server.alerts.service import AlertService, SseSubscriber
from vehicle_server.auth import is_user, resolve_token, username_of
from vehicle_server.config import Settings
from vehicle_server.errors import AUTHED, error_responses
from vehicle_server.notifications_api import scope_devices

HEARTBEAT_PERIOD_S = 15.0
HEARTBEAT_FRAME = ": heartbeat\n\n"

_SSE_DOC: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Server-Sent Events stream of alert and clear events (D-129).",
        "content": {
            "text/event-stream": {
                "schema": {"type": "string"},
                "example": 'event: alert\ndata: {"event": "alert", "rule_id": "ALR-001"}\n\n',
            }
        },
    }
}


def sse_frame(payload: dict[str, Any], counter: int) -> str:
    """One SSE message; the JSON is single-line so no `data:` continuation is needed."""
    return f"id: {counter}\nevent: {payload['event']}\ndata: {json.dumps(payload)}\n\n"


async def event_stream(
    service: AlertService,
    sub: SseSubscriber,
    is_disconnected: Callable[[], Any],
    heartbeat_s: float = HEARTBEAT_PERIOD_S,
    still_allowed: Callable[[], bool] | None = None,
) -> AsyncIterator[str]:
    """Yields SSE frames until the client leaves or the service closes the stream.

    `still_allowed` runs (in a thread) at least every `heartbeat_s` and before a later event is
    sent; False ends the stream, so a logged-out or disabled user stops receiving alerts.
    """
    counter = 0
    checked = time.monotonic()

    async def allowed() -> bool:
        return still_allowed is None or await asyncio.to_thread(still_allowed)

    try:
        yield HEARTBEAT_FRAME
        while True:
            try:
                item = await asyncio.wait_for(sub.queue.get(), heartbeat_s)
            except TimeoutError:
                if await is_disconnected() or not await allowed():
                    return
                checked = time.monotonic()
                yield HEARTBEAT_FRAME
                continue
            if item is None:  # shutdown
                return
            if time.monotonic() - checked >= heartbeat_s:
                if not await allowed():
                    return
                checked = time.monotonic()
            counter += 1
            yield sse_frame(item, counter)
    finally:
        service.unsubscribe(sub)


def build_router(require_token: Callable[..., str], settings: Settings) -> APIRouter:
    router = APIRouter(tags=["alerts"])

    @router.get(
        "/alerts/stream",
        response_class=StreamingResponse,
        responses={**_SSE_DOC, **error_responses(*AUTHED, 422, 429)},
    )
    async def alerts_stream(
        request: Request,
        caller: str = Depends(require_token),
        locale: Annotated[i18n.Locale, Query()] = i18n.DEFAULT_LOCALE,
    ) -> StreamingResponse:
        accounts: AccountStore = request.app.state.accounts
        service: AlertService = request.app.state.alert_service
        devices = scope_devices(caller, settings, accounts, request.state.user_devices)
        sub = service.subscribe(devices, locale=locale)
        if sub is None:
            raise HTTPException(
                status_code=429, detail="too many alert streams", headers={"Retry-After": "5"}
            )

        def still_allowed() -> bool:
            token = request.headers.get("authorization", "").partition(" ")[2]
            if caller != resolve_token(
                token, settings.api_token, settings.device_tokens, accounts.user_from_token
            ):
                return False
            owned = accounts.devices_of(username_of(caller)) if is_user(caller) else frozenset()
            sub.device_ids = scope_devices(caller, settings, accounts, owned)
            return True

        return StreamingResponse(
            event_stream(service, sub, request.is_disconnected, still_allowed=still_allowed),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return router
