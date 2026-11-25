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
- Close codes: 1008 bad or missing hello/token, 1011 VEHICLE_API_TOKEN not configured.

Live sources: "none" (default; heartbeats only), "mock" (MockCanStreamer, synthetic data
built from defs) or "mqtt" (D-109: signals from the Raspi over MQTT 5, see mqtt_live.py; chosen
automatically when VEHICLE_MQTT_URL is set). MQTT batches carry `signals` and `device_id`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field

from fastapi import WebSocket, WebSocketDisconnect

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


@dataclass(eq=False)
class Subscriber:
    channels: frozenset[int] | None = None
    ids: frozenset[int] | None = None
    # Least privilege (audit A-2): a device token sees only the batches of its own device.
    # None = sees everything (operator and `reader` devices).
    device_id: str | None = None
    # A user token (D-122) sees the batches of every device bound to its vehicles.
    device_ids: frozenset[str] | None = None
    queue: asyncio.Queue[StreamBatchDto] = field(
        default_factory=lambda: asyncio.Queue(maxsize=QUEUE_BATCHES)
    )
    dropped: int = 0

    def accepts(self, batch: StreamBatchDto) -> bool:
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

    def __init__(self, source: str = "none") -> None:
        if source not in LIVE_SOURCES:
            raise ValueError(f"unknown live source {source!r}, expected one of {LIVE_SOURCES}")
        self.source = source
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
    ) -> Subscriber:
        sub = Subscriber(channels=channels, ids=ids, device_id=device_id, device_ids=device_ids)
        self._subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        self._subscribers.discard(sub)

    def publish(self, batch: StreamBatchDto) -> None:
        for sub in self._subscribers:
            if not sub.accepts(batch):
                continue
            if sub.queue.full():
                sub.queue.get_nowait()
                sub.dropped += 1
            sub.queue.put_nowait(sub.select(batch))

    async def run_mock(self, rate_hz: int = 50) -> None:
        """Producer for source "mock": publishes until cancelled, idle without clients."""
        streamer = MockCanStreamer()
        async for batch in streamer.stream_batches(rate_hz=rate_hz):
            if self._subscribers:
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


async def serve_client(
    websocket: WebSocket,
    hub: LiveHub,
    api_token: str | None,
    device_tokens: tuple[tuple[str, str], ...] = (),
    reader_ids: frozenset[str] = frozenset(),
    accounts: AccountStore | None = None,
) -> None:
    await websocket.accept()
    if not auth_configured(api_token, device_tokens, accounts is not None and accounts.has_users()):
        await websocket.close(CLOSE_NOT_CONFIGURED, "no API token is configured")
        return
    if hub.unauthenticated >= MAX_UNAUTHENTICATED or hub.subscriber_count >= MAX_SUBSCRIBERS:
        await websocket.close(CLOSE_TRY_LATER, "too many connections")
        return
    hub.unauthenticated += 1
    try:
        raw = await asyncio.wait_for(websocket.receive_text(), HELLO_TIMEOUT_S)
        if len(raw) > MAX_HELLO_BYTES:
            raise ValueError("hello too large")
        hello = json.loads(raw)
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            raise ValueError("first message must be a hello")
        token = hello.get("token")
        # Constant-time comparison against every candidate (operator + device tokens).
        caller = (
            resolve_token(
                token,
                api_token,
                device_tokens,
                accounts.user_from_token if accounts is not None else None,
            )
            if isinstance(token, str)
            else None
        )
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

    user_devices = (
        accounts.devices_of(username_of(caller))
        if accounts is not None and is_user(caller)
        else None
    )
    sub = hub.subscribe(
        channels=channels,
        ids=ids,
        device_id=None if can_read_all(caller, reader_ids) or is_user(caller) else caller,
        device_ids=user_devices,
    )
    try:
        await websocket.send_text(_heartbeat(hub, sub))
        last_beat = time.monotonic()
        while True:
            timeout = max(0.0, HEARTBEAT_PERIOD_S - (time.monotonic() - last_beat))
            try:
                batch = await asyncio.wait_for(sub.queue.get(), timeout)
            except TimeoutError:
                batch = None
            if batch is not None:
                await websocket.send_text(
                    StreamMessageDto(type="batch", payload=batch).model_dump_json()
                )
            if time.monotonic() - last_beat >= HEARTBEAT_PERIOD_S:
                await websocket.send_text(_heartbeat(hub, sub))
                last_beat = time.monotonic()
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
