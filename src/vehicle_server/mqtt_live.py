"""Server side of the live MQTT transport (D-109): subscriber, live cache, /ws/live feed.

Enabled only when VEHICLE_MQTT_URL is set. One asyncio task subscribes (QoS 1) to the
device topics of `mqtt_topics`, validates every topic and payload, keeps the last value per
device and signal in a `LiveCache`, and publishes the accepted signals to the existing
`LiveHub` (so GET /ws/live clients see them as `batch` messages with `signals` and
`device_id`). The post-ride bulk upload is unrelated and unchanged.

The broker client is injected (`ClientFactory`): production uses aiomqtt (optional `mqtt`
dependency group, imported lazily), tests pass a fake, no broker is needed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from vehicle_server import mqtt_topics as topics
from vehicle_server.config import parse_mqtt_url
from vehicle_server.schemas.stream import DecodedSignalDto, StreamBatchDto
from vehicle_server.stream import LiveHub

log = logging.getLogger(__name__)

RECONNECT_MIN_S = 1.0
RECONNECT_MAX_S = 30.0
_LOG_EVERY_S = 30.0  # rate limit of the "rejected message" warning


@dataclass
class LiveCache:
    """Last accepted value per device and signal, plus the last health summary."""

    signals: dict[str, dict[str, tuple[int, float | int | bool | str]]] = field(
        default_factory=dict
    )
    health: dict[str, tuple[int, dict[str, Any]]] = field(default_factory=dict)

    def set_signal(self, device_id: str, name: str, ts_ms: int, value: Any) -> bool:
        """Stores the value unless an equal or newer one is cached; returns True if stored."""
        per_device = self.signals.setdefault(device_id, {})
        current = per_device.get(name)
        if current is not None and current[0] > ts_ms:
            return False
        per_device[name] = (ts_ms, value)
        return True

    def is_valid(self, device_id: str, name: str) -> bool:
        """False while the signal's validity flag says so. The flag is a signal of its own, so
        it arrives in another message than the value; a signal without a flag is valid."""
        companion = topics.validity_companions().get(name)
        flag = self.signals.get(device_id, {}).get(companion) if companion else None
        return flag is None or flag[1] is not False

    def snapshot(self, device_id: str) -> dict[str, dict[str, Any]]:
        return {
            name: {"ts": ts, "value": value}
            for name, (ts, value) in self.signals.get(device_id, {}).items()
        }


class MqttMessage(Protocol):
    topic: Any  # str or aiomqtt.Topic; str() gives the topic string
    payload: Any  # bytes
    retain: Any  # truthy when the broker replays a retained message on subscribe


class MqttClient(Protocol):
    messages: AsyncIterator[MqttMessage]

    async def subscribe(self, topic: str, qos: int = 0) -> Any: ...


ClientFactory = Callable[[], contextlib.AbstractAsyncContextManager[MqttClient]]


class LiveIngest:
    """Turns broker messages into cache updates and hub batches. Never raises on bad input."""

    def __init__(
        self,
        cache: LiveCache,
        hub: LiveHub | None = None,
        signals: frozenset[str] | None = None,
        clock_us: Callable[[], int] = lambda: int(time.time() * 1_000_000),
    ) -> None:
        self.cache = cache
        self.hub = hub
        self._signals = signals
        self._clock_us = clock_us
        self.accepted = 0
        self.rejected = 0
        self._last_warn = 0.0

    def _reject(self, reason: str, topic: str) -> None:
        self.rejected += 1
        now = time.monotonic()
        if now - self._last_warn >= _LOG_EVERY_S:
            self._last_warn = now
            # Topic only; payloads can hold a position and are never logged.
            log.warning("mqtt message rejected (%s) on %.80r", reason, topic)

    def handle(self, topic: str, payload: bytes, retained: bool = False) -> bool:
        """Processes one message; returns True if it was accepted.

        `retained`: the broker replayed it on subscribe, so it can be any age.
        """
        try:
            parsed = topics.parse_topic(topic, self._signals)
            if parsed.kind == topics.KIND_LIVE:
                assert parsed.signal is not None
                ts_ms, value = topics.parse_live_payload(payload)
                self._store(parsed.device_id, {parsed.signal: value}, ts_ms)
            elif parsed.kind == topics.KIND_HEALTH:
                ts = int(time.time() * 1000)
                self.cache.health[parsed.device_id] = (
                    ts,
                    topics.parse_health_payload(payload),
                )
            else:
                values = topics.parse_state_payload(payload, self._signals)
                self._apply_state(parsed.device_id, values, retained)
        except (topics.TopicError, topics.PayloadError) as exc:
            self._reject(str(exc), topic)
            return False
        self.accepted += 1
        return True

    def _apply_state(self, device_id: str, values: dict[str, Any], retained: bool) -> None:
        """The state holds the last value of EVERY signal and says nothing about its age.

        So an entry equal to the cached value is not a new sample: a signal that went silent
        must look silent to the alert engine. A different one is news (the publisher's rate
        limit can skip the last change of a signal) and is passed on, unless the broker
        replayed the message: then it only seeds the cache. The cached `ts` stays the one of
        the last live value (0 = none yet), so the next live value always wins, whatever the
        network delay or the difference between the two clocks.
        """
        cached = self.cache.signals.get(device_id, {})
        now_us = self._clock_us()
        changed: list[str] = []
        for name, value in values.items():
            current = cached.get(name)
            if current is not None and current[1] == value:
                continue
            self.cache.set_signal(device_id, name, current[0] if current else 0, value)
            changed.append(name)
        # After the loop: the flag can come behind its value in the same state.
        news = [
            DecodedSignalDto(
                name=name,
                value=values[name],
                unit=topics.unit(name),
                timestamp_us=now_us,
                is_valid=self.cache.is_valid(device_id, name),
            )
            for name in changed
        ]
        if news and not retained and self.hub is not None:
            self.hub.publish(StreamBatchDto(timestamp_us=now_us, signals=news, device_id=device_id))

    def _store(self, device_id: str, values: dict[str, Any], ts_ms: int) -> None:
        stored = [n for n, v in values.items() if self.cache.set_signal(device_id, n, ts_ms, v)]
        fresh = [
            DecodedSignalDto(
                name=name,
                value=values[name],
                unit=topics.unit(name),
                timestamp_us=ts_ms * 1000,
                is_valid=self.cache.is_valid(device_id, name),
            )
            for name in stored
        ]
        if fresh and self.hub is not None:
            self.hub.publish(
                StreamBatchDto(timestamp_us=self._clock_us(), signals=fresh, device_id=device_id)
            )


async def run_subscriber(factory: ClientFactory, ingest: LiveIngest) -> None:
    """Connects, subscribes and ingests until cancelled; reconnects with backoff."""
    delay = RECONNECT_MIN_S
    while True:
        try:
            async with factory() as client:
                for pattern in topics.SUBSCRIPTIONS:
                    await client.subscribe(pattern, qos=1)
                log.info("mqtt connected, subscribed to %d patterns", len(topics.SUBSCRIPTIONS))
                delay = RECONNECT_MIN_S
                async for message in client.messages:
                    payload = message.payload
                    ingest.handle(
                        str(message.topic),
                        payload if isinstance(payload, bytes | bytearray) else b"",
                        retained=bool(message.retain),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # broker down, auth refused, dropped connection
            log.warning(
                "mqtt connection lost (%s: %s); retrying in %.0f s", type(exc).__name__, exc, delay
            )
        await asyncio.sleep(delay)
        delay = min(delay * 2, RECONNECT_MAX_S)


def aiomqtt_factory(url: str, username: str | None, password: str | None) -> ClientFactory:
    """The production client: aiomqtt over MQTT 5 (needs the `mqtt` extra)."""
    try:
        import aiomqtt
    except ImportError as exc:
        raise RuntimeError(
            "VEHICLE_MQTT_URL is set but aiomqtt is not installed (install the `mqtt` extra)"
        ) from exc
    endpoint = parse_mqtt_url(url)

    def make() -> Any:
        return aiomqtt.Client(
            hostname=endpoint.host,
            port=endpoint.port,
            username=username,
            password=password,
            protocol=aiomqtt.ProtocolVersion.V5,
            # The broker enforces client id == username (use_username_as_clientid), so a device
            # cannot take this id over (audit A-7).
            identifier=username or "vehicle-server",
            tls_params=aiomqtt.TLSParameters() if endpoint.tls else None,
            keepalive=30,
        )

    return make


@contextlib.asynccontextmanager
async def running_mqtt(factory: ClientFactory | None, ingest: LiveIngest):
    """Runs the subscriber task for the app's lifetime (nothing when `factory` is None)."""
    task = asyncio.create_task(run_subscriber(factory, ingest)) if factory else None
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
