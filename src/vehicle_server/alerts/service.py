"""Live alert service (D-129 item 3): one engine per device on the samples of the live hub.

`LiveHub.publish` calls `on_batch` for every batch of the mock and MQTT sources, so the engine
sees exactly the samples `/ws/live` carries. The engine's clock is the server's receive time on
a monotonic clock (`clock`): neither a device clock nor a correction of the server's own clock
(a Pi that gets its time minutes after boot) can stretch a debounce, end a ride or block new
samples. Stored and pushed events carry the wall time (`wall_clock`). The periodic
`tick` (every `TICK_PERIOD_S`) lets silent signals and ended rides be noticed.

Each fired alert is (a) stored as an `anomaly` notification (D-123 API, severity critical for
P1 and warning for P2, `session_id` null) and (b) pushed to the SSE subscribers
(`GET /alerts/stream`) and to the `/ws/live` clients as an `alert` message. A `clear` event is
pushed only. A store failure is logged and never stops the stream or the other devices.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from vehicle_server import i18n, notifications
from vehicle_server.alerts import live
from vehicle_server.alerts.engine import AlertEngine, AlertEvent
from vehicle_server.schemas.stream import StreamBatchDto
from vehicle_server.stream import LiveHub

log = logging.getLogger(__name__)

TICK_PERIOD_S = 1.0
SSE_QUEUE_EVENTS = 64
MAX_SSE_SUBSCRIBERS = 64
MAX_ENGINES = 256  # devices with a live engine; the mock and a few Pis are far below this


@dataclass(eq=False)
class SseSubscriber:
    """One `GET /alerts/stream` client. `device_ids` None = every device (operator)."""

    device_ids: frozenset[str] | None
    locale: i18n.Locale = i18n.DEFAULT_LOCALE
    queue: asyncio.Queue[dict[str, Any] | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=SSE_QUEUE_EVENTS)
    )
    dropped: int = 0

    def accepts(self, device_id: str | None) -> bool:
        if self.device_ids is None:
            return True
        return device_id is not None and device_id in self.device_ids


class AlertService:
    def __init__(
        self,
        notifications_db: Path,
        hub: LiveHub | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.notifications_db = notifications_db
        self.hub = hub
        self.clock = clock
        self.wall_clock = wall_clock
        self._engines: dict[str | None, AlertEngine] = {}
        self._invalid: dict[str | None, set[str]] = {}  # signals last flagged invalid
        self._subscribers: set[SseSubscriber] = set()
        self._open: dict[tuple[str | None, str], int | None] = {}
        self._wanted = AlertEngine().signals
        self._rules = {r.id: r for r in AlertEngine().rules}
        self.stored = 0
        self.store_errors = 0

    # ------------------------------------------------------------ subscribers (SSE)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(
        self, device_ids: frozenset[str] | None, locale: i18n.Locale = i18n.DEFAULT_LOCALE
    ) -> SseSubscriber | None:
        """None when the subscriber limit is reached."""
        if len(self._subscribers) >= MAX_SSE_SUBSCRIBERS:
            return None
        sub = SseSubscriber(device_ids, locale=i18n.resolve_locale(locale))
        self._subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: SseSubscriber) -> None:
        self._subscribers.discard(sub)

    def close(self) -> None:
        """Ends every open stream (shutdown): each subscriber receives the end marker."""
        for sub in list(self._subscribers):
            self._put(sub, None)
        self._subscribers.clear()

    @staticmethod
    def _put(sub: SseSubscriber, item: dict[str, Any] | None) -> None:
        if sub.queue.full():
            sub.queue.get_nowait()
            sub.dropped += 1
        sub.queue.put_nowait(item)

    # ------------------------------------------------------------ evaluation

    def on_batch(self, batch: StreamBatchDto) -> None:
        invalid = self._invalid.get(batch.device_id, set())
        samples = live.extract_samples(batch, self._wanted, invalid)
        if invalid and len(self._invalid) < MAX_ENGINES:
            self._invalid[batch.device_id] = invalid
        if not samples:
            return
        engine = self._engine(batch.device_id)
        if engine is None:
            return
        self._dispatch(batch.device_id, engine.feed(self.clock(), samples))

    def tick(self) -> None:
        now = self.clock()
        for device_id, engine in list(self._engines.items()):
            self._dispatch(device_id, engine.tick(now))

    def _engine(self, device_id: str | None) -> AlertEngine | None:
        engine = self._engines.get(device_id)
        if engine is None:
            if len(self._engines) >= MAX_ENGINES:
                return None  # a flood of device ids cannot grow the state without bound
            engine = self._engines[device_id] = AlertEngine()
        return engine

    def _dispatch(self, device_id: str | None, events: list[AlertEvent]) -> None:
        for timed in events:
            event = replace(timed, ts=self.wall_clock())
            rule = self._rules[event.rule_id]
            label = rule.signal.partition(".")[2].lower().replace("_", " ")
            template_key, template_params = live.body_template(event, label, rule.sustain_s)
            body_en = notifications.render_alert_body(template_key, template_params, "en")
            key = (device_id, event.rule_id)
            if event.kind == "alert":
                self._open[key] = self._store(
                    device_id, event, body_en, template_key, template_params
                )
            alert_id = self._open.pop(key, None) if event.kind == "clear" else self._open.get(key)
            payload_by_locale: dict[i18n.Locale, dict[str, Any]] = {
                "en": live.event_payload(event, device_id, alert_id, body_en)
            }
            for sub in list(self._subscribers):
                if sub.accepts(device_id):
                    if sub.locale not in payload_by_locale:
                        sub_body = notifications.render_alert_body(
                            template_key, template_params, sub.locale
                        )
                        payload_by_locale[sub.locale] = live.event_payload(
                            event, device_id, alert_id, sub_body, sub.locale
                        )
                    self._put(sub, payload_by_locale[sub.locale])
            if self.hub is not None:
                for loc in i18n.LOCALES:
                    if loc not in payload_by_locale:
                        text = notifications.render_alert_body(template_key, template_params, loc)
                        payload_by_locale[loc] = live.event_payload(
                            event, device_id, alert_id, text, loc
                        )
                self.hub.publish_alert(device_id, payload_by_locale)

    def _store(
        self,
        device_id: str | None,
        event: AlertEvent,
        body: str,
        template_key: str,
        template_params: dict[str, Any],
    ) -> int | None:
        try:
            stored = notifications.add_anomaly(
                self.notifications_db,
                device_id,
                live.notification_draft(event, body, template_key, template_params),
                dedupe_suffix=f"live-{int(event.ts * 1000)}",
                created_utc=live.iso_utc(event.ts)[:19] + "Z",
            )
        except Exception as exc:  # noqa: BLE001 - the stream must outlive a full disk
            self.store_errors += 1
            log.warning("anomaly notification not stored: %s", type(exc).__name__)
            return None
        self.stored += 1
        return stored

    # ------------------------------------------------------------ lifecycle

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Attaches to the hub and runs the periodic tick for the app's lifetime."""
        if self.hub is not None:
            self.hub.taps.append(self.on_batch)
        task = asyncio.create_task(self._tick_loop())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            if self.hub is not None and self.on_batch in self.hub.taps:
                self.hub.taps.remove(self.on_batch)
            self.close()

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(TICK_PERIOD_S)
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - evaluation errors must not kill the loop
                log.exception("alert tick failed")
