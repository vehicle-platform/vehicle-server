"""Live stream fan-out for GET /ws/live (vehicle-analyzer live source, D-081).

One producer publishes StreamBatchDto batches into a LiveHub; every WebSocket client
has its own bounded queue. A slow client never blocks the producer or the other
clients: when its queue is full the oldest batch is dropped and counted.

Protocol (JSON text messages):
- client -> server, first message within HELLO_TIMEOUT_S:
  {"type": "hello", "token": "<VEHICLE_API_TOKEN>", "channels": [1, 2], "ids": [32, 272]}
  (`channels` and `ids` are optional frame filters; decoded signals are not filtered).
  The token travels in the message, never in the URL.
- server -> client: StreamMessageDto envelopes, {"type": "batch", "payload": ...} and
  every HEARTBEAT_PERIOD_S {"type": "heartbeat", "payload": {"source", "dropped", ...}}.
  D-129: {"type": "alert", "payload": {"event": "alert" | "clear", "rule_id", "class", ...}} for
  the in-ride alerts of the device(s) the client may see (same shape as `GET /alerts/stream`).
- With every heartbeat the token is checked again: a logout, a disabled account or an expired
  token closes the socket (1008), and a newly claimed vehicle joins the user's device scope.
- Close codes: 1008 bad, missing or no longer valid hello/token, 1011
  VEHICLE_API_TOKEN not configured.

Live sources: "none" (default; heartbeats only), "mock" (MockCanStreamer, synthetic data
built from defs) or "mqtt" (D-109: signals from the Raspi over MQTT 5, see mqtt_live.py; chosen
automatically when VEHICLE_MQTT_URL is set). MQTT batches carry `signals` and `device_id`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from vehicle_server import i18n
from vehicle_server.accounts import AccountStore
from vehicle_server.auth import (
    auth_configured,
    can_read_all,
    is_user,
    resolve_token,
    username_of,
)
from vehicle_server.mock_stream import MockCanStreamer
from vehicle_server.schemas.stream import StreamBatchDto, StreamMessageDto

log = logging.getLogger(__name__)

LIVE_SOURCES = ("none", "mock", "mqtt")
QUEUE_BATCHES = 256  # ~5 s at the mock's 50 Hz
HELLO_TIMEOUT_S = 5.0
HEARTBEAT_PERIOD_S = 5.0
CLOSE_POLICY = 1008
CLOSE_NOT_CONFIGURED = 1011
CLOSE_TRY_LATER = 1013
MAX_HELLO_BYTES = 4096  # a hello is ~100 bytes; uvicorn's ws_max_size caps the frame itself
MAX_UNAUTHENTICATED = 32  # sockets that are connected but have not sent a valid hello yet
MAX_SUBSCRIBERS = 64


@dataclass(frozen=True)
class AlertMessage:
    """An in-ride alert event (D-129) on its way to the `/ws/live` clients of its device."""

    device_id: str | None
    payloads: dict[i18n.Locale, dict[str, Any]]  # the event rendered once per locale


@dataclass(eq=False)
class Subscriber:
    channels: frozenset[int] | None = None
    ids: frozenset[int] | None = None
    # Least privilege (audit A-2): a device token sees only the batches of its own device.
    # None = sees everything (operator and `reader` devices).
    device_id: str | None = None
    # A user token (D-122) sees the batches of every device bound to its vehicles.
    device_ids: frozenset[str] | None = None
    queue: asyncio.Queue[StreamBatchDto | AlertMessage] = field(
        default_factory=lambda: asyncio.Queue(maxsize=QUEUE_BATCHES)
    )
    dropped: int = 0
    locale: i18n.Locale = i18n.DEFAULT_LOCALE  # language of the `alert` texts it receives

    def accepts(self, batch: StreamBatchDto | AlertMessage) -> bool:
        batch_device = getattr(batch, "device_id", None)
        if self.device_ids is not None:
            return batch_device is not None and batch_device in self.device_ids
        return self.device_id is None or batch_device == self.device_id

    def select(self, batch: StreamBatchDto) -> StreamBatchDto:
        if self.channels is None and self.ids is None:
            return batch
        frames = [
            f
            for f in batch.frames
            if (self.channels is None or f.channel in self.channels)
            and (self.ids is None or f.id in self.ids)
        ]
        return batch.model_copy(update={"frames": frames})


class LiveHub:
    """Non-blocking publisher with one bounded queue per subscriber."""

    def __init__(
        self,
        source: str = "none",
        mock_scenario: str = "normal",
        mock_device_id: str | None = None,
    ) -> None:
        if source not in LIVE_SOURCES:
            raise ValueError(f"unknown live source {source!r}, expected one of {LIVE_SOURCES}")
        self.source = source
        self.mock_scenario = mock_scenario
        self.mock_device_id = mock_device_id
        # In-process consumers of every published batch (the alert service, D-129): called
        # synchronously, so they must be cheap; a failing tap never reaches the producer.
        self.taps: list[Callable[[StreamBatchDto], None]] = []
        self._subscribers: set[Subscriber] = set()
        self.unauthenticated = 0

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(
        self,
        channels: frozenset[int] | None = None,
        ids: frozenset[int] | None = None,
        device_id: str | None = None,
        device_ids: frozenset[str] | None = None,
        locale: i18n.Locale = i18n.DEFAULT_LOCALE,
    ) -> Subscriber:
        sub = Subscriber(
            channels=channels, ids=ids, device_id=device_id, device_ids=device_ids, locale=locale
        )
        self._subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        self._subscribers.discard(sub)

    def publish(self, batch: StreamBatchDto) -> None:
        for tap in self.taps:
            try:
                tap(batch)
            except Exception:  # noqa: BLE001 - a consumer must not break the live feed
                log.exception("live tap failed")
        self._deliver(batch)

    def publish_alert(
        self, device_id: str | None, payloads: dict[i18n.Locale, dict[str, Any]]
    ) -> None:
        """Sends an alert event to the clients that may see `device_id` (not filtered further).

        `payloads` holds the event once per locale; each client gets its own locale's text.
        """
        self._deliver(AlertMessage(device_id, payloads))

    def _deliver(self, item: StreamBatchDto | AlertMessage) -> None:
        for sub in self._subscribers:
            if not sub.accepts(item):
                continue
            if sub.queue.full():
                sub.queue.get_nowait()
                sub.dropped += 1
            sub.queue.put_nowait(item if isinstance(item, AlertMessage) else sub.select(item))

    async def run_mock(self, rate_hz: int = 50) -> None:
        """Producer for source "mock": publishes until cancelled, idle without clients."""
        streamer = MockCanStreamer(scenario=self.mock_scenario, device_id=self.mock_device_id)
        async for batch in streamer.stream_batches(rate_hz=rate_hz):
            if self._subscribers or self.taps:
                self.publish(batch)


def _int_set(value: object) -> frozenset[int] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        raise ValueError("expected a list of integers")
    return frozenset(value)


def _heartbeat(hub: LiveHub, sub: Subscriber) -> str:
    # A plain dict: through StreamMessageDto's payload union pydantic would coerce it
    # into StreamBatchDto (only timestamp_us is required there) and drop the fields.
    payload = {
        "timestamp_us": int(time.time() * 1_000_000),
        "source": hub.source,
        "dropped": sub.dropped,
    }
    return json.dumps({"type": "heartbeat", "payload": payload})


def _early_rejection(locale: str, configured: bool, busy: bool) -> tuple[int, str] | None:
    """Close code and reason for a connection refused before its hello, else None."""
    if locale not in i18n.LOCALES:
        return CLOSE_POLICY, f"locale must be one of {', '.join(i18n.LOCALES)}"
    if not configured:
        return CLOSE_NOT_CONFIGURED, "no API token is configured"
    if busy:
        return CLOSE_TRY_LATER, "too many connections"
    return None


async def _pump(
    websocket: WebSocket, hub: LiveHub, sub: Subscriber, refresh: Callable[[], bool]
) -> None:
    """Sends batches, alerts and heartbeats until the client leaves or `refresh` (run in a
    thread before each heartbeat) says that its token is no longer valid."""
    await websocket.send_text(_heartbeat(hub, sub))
    last_beat = time.monotonic()
    while True:
        timeout = max(0.0, HEARTBEAT_PERIOD_S - (time.monotonic() - last_beat))
        try:
            batch = await asyncio.wait_for(sub.queue.get(), timeout)
        except TimeoutError:
            batch = None
        if isinstance(batch, AlertMessage):
            payload = batch.payloads.get(sub.locale) or batch.payloads[i18n.DEFAULT_LOCALE]
            await websocket.send_text(json.dumps({"type": "alert", "payload": payload}))
        elif batch is not None:
            await websocket.send_text(
                StreamMessageDto(type="batch", payload=batch).model_dump_json()
            )
        if time.monotonic() - last_beat >= HEARTBEAT_PERIOD_S:
            if not await asyncio.to_thread(refresh):
                await websocket.close(CLOSE_POLICY, "the token is no longer valid")
                return
            await websocket.send_text(_heartbeat(hub, sub))
            last_beat = time.monotonic()


async def serve_client(
    websocket: WebSocket,
    hub: LiveHub,
    api_token: str | None,
    device_tokens: tuple[tuple[str, str], ...] = (),
    reader_ids: frozenset[str] = frozenset(),
    accounts: AccountStore | None = None,
) -> None:
    await websocket.accept()
    locale = websocket.query_params.get("locale", i18n.DEFAULT_LOCALE)
    configured = auth_configured(
        api_token, device_tokens, accounts is not None and accounts.has_users()
    )
    busy = hub.unauthenticated >= MAX_UNAUTHENTICATED or hub.subscriber_count >= MAX_SUBSCRIBERS
    rejection = _early_rejection(locale, configured, busy)
    if rejection is not None:
        await websocket.close(*rejection)
        return

    def authenticate(token: str) -> str | None:
        # Constant-time comparison against every candidate (operator + device tokens).
        return resolve_token(
            token,
            api_token,
            device_tokens,
            accounts.user_from_token if accounts is not None else None,
        )

    def devices_of(caller: str) -> frozenset[str] | None:
        if accounts is None or not is_user(caller):
            return None
        return accounts.devices_of(username_of(caller))

    hub.unauthenticated += 1
    try:
        raw = await asyncio.wait_for(websocket.receive_text(), HELLO_TIMEOUT_S)
        if len(raw) > MAX_HELLO_BYTES:
            raise ValueError("hello too large")
        hello = json.loads(raw)
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            raise ValueError("first message must be a hello")
        token = hello.get("token")
        caller = authenticate(token) if isinstance(token, str) else None
        if caller is None:
            raise PermissionError("missing or invalid token")
        channels = _int_set(hello.get("channels"))
        ids = _int_set(hello.get("ids"))
    except (TimeoutError, ValueError, PermissionError):
        await websocket.close(CLOSE_POLICY, "hello with a valid token required")
        return
    except WebSocketDisconnect:
        return
    finally:
        hub.unauthenticated -= 1

    sub = hub.subscribe(
        channels=channels,
        ids=ids,
        device_id=None if can_read_all(caller, reader_ids) or is_user(caller) else caller,
        device_ids=devices_of(caller),
        locale=i18n.resolve_locale(locale),
    )

    def refresh() -> bool:
        if authenticate(token) != caller:
            return False
        sub.device_ids = devices_of(caller)
        return True

    try:
        await _pump(websocket, hub, sub, refresh)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.unsubscribe(sub)


@contextlib.asynccontextmanager
async def running_source(hub: LiveHub):
    """Runs the hub's producer for the lifetime of the app (nothing for "none")."""
    task = asyncio.create_task(hub.run_mock()) if hub.source == "mock" else None
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
