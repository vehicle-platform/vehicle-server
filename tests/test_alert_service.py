"""D-129 live alerts: sample mapping, service, mock scenarios, SSE, WS, replay, notifications."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from vehicle_server import cli, i18n, mqtt_live, mqtt_topics, notifications, stream
from vehicle_server.alerts import live, replay
from vehicle_server.alerts.service import AlertService
from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.config import Settings
from vehicle_server.defs import alert_rules
from vehicle_server.derived.inputs import Series
from vehicle_server.ingest import ingest_path
from vehicle_server.mock_stream import SCENARIOS, MockCanStreamer
from vehicle_server.schemas.stream import DecodedSignalDto, StreamBatchDto

from .make_demo_session import build

OP = "op-token-0123456789"
TOK_A = "tok-device-a-0123456789"


class Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def sig(name: str, value: float | bool | str, valid: bool = True) -> DecodedSignalDto:
    return DecodedSignalDto(name=name, value=value, timestamp_us=0, is_valid=valid)


def batch(*signals: DecodedSignalDto, device: str | None = "dev-a") -> StreamBatchDto:
    return StreamBatchDto(timestamp_us=0, signals=list(signals), device_id=device)


def hot(coolant: float = 120.0) -> StreamBatchDto:
    return batch(
        sig("ENGINE_SPEED", 3000),
        sig("VEHICLE_SPEED", 40),
        sig("COOLANT_TEMP", coolant),
        sig("BATTERY_VOLTAGE", 14.1),
    )


def make_service(tmp_path: Path, hub: stream.LiveHub | None = None) -> tuple[AlertService, Clock]:
    clock = Clock()
    return AlertService(tmp_path / "notifications.sqlite", hub, clock, clock), clock


# ------------------------------------------------------------------ sample mapping


def test_extract_mock_names_and_unknowns() -> None:
    wanted = frozenset({"did.COOLANT_TEMP", "did.ENGINE_SPEED"})
    out = live.extract_samples(
        batch(sig("COOLANT_TEMP", 90), sig("LEAN_ANGLE", 5), sig("ENGINE_SPEED", 2000, False)),
        wanted,
    )
    assert out == {"did.COOLANT_TEMP": 90.0}


def test_extract_vss_paths_map_through_defs() -> None:
    wanted = frozenset({"did.COOLANT_TEMP", "did.BATTERY_VOLTAGE"})
    out = live.extract_samples(
        batch(
            sig("Vehicle.Powertrain.CombustionEngine.EngineCoolant.Temperature", 95.5),
            sig("Vehicle.LowVoltageBattery.CurrentVoltage", 13.9),
            sig("Vehicle.Powertrain.CombustionEngine.Speed", 2000),
        ),
        wanted,
    )
    assert out == {"did.COOLANT_TEMP": 95.5, "did.BATTERY_VOLTAGE": 13.9}


def test_validity_companion_drops_the_sample() -> None:
    wanted = frozenset({"did.COOLANT_TEMP"})
    bad = batch(
        sig("Vehicle.Powertrain.CombustionEngine.EngineCoolant.Temperature", 95.0),
        sig("Vehicle.Motorcycle.Validity.CoolantTemp", False),
    )
    assert live.extract_samples(bad, wanted) == {}
    good = batch(
        sig("Vehicle.Powertrain.CombustionEngine.EngineCoolant.Temperature", 95.0),
        sig("Vehicle.Motorcycle.Validity.CoolantTemp", True),
    )
    assert live.extract_samples(good, wanted) == {"did.COOLANT_TEMP": 95.0}


def test_validity_flag_of_an_earlier_batch_still_counts() -> None:
    wanted = frozenset({"did.COOLANT_TEMP"})
    temperature = batch(sig("Vehicle.Powertrain.CombustionEngine.EngineCoolant.Temperature", 95.0))
    flags: set[str] = set()
    live.extract_samples(
        batch(sig("Vehicle.Motorcycle.Validity.CoolantTemp", False)), wanted, flags
    )
    assert live.extract_samples(temperature, wanted, flags) == {}
    live.extract_samples(batch(sig("Vehicle.Motorcycle.Validity.CoolantTemp", True)), wanted, flags)
    assert live.extract_samples(temperature, wanted, flags) == {"did.COOLANT_TEMP": 95.0}


def test_non_numeric_values_are_ignored() -> None:
    wanted = frozenset({"did.COOLANT_TEMP"})
    assert live.extract_samples(batch(sig("COOLANT_TEMP", "hot")), wanted) == {}


# ------------------------------------------------------------------ service


def run_hot(service: AlertService, clock: Clock, seconds: int, coolant: float = 120.0) -> None:
    for _ in range(seconds):
        clock.t += 1.0
        service.on_batch(hot(coolant))


def test_alert_is_stored_and_pushed_then_clears(tmp_path: Path) -> None:
    hub = stream.LiveHub()
    ws = hub.subscribe()
    service, clock = make_service(tmp_path, hub)
    sse = service.subscribe(None)
    assert sse is not None
    sse_tr = service.subscribe(None, locale="tr")
    assert sse_tr is not None
    run_hot(service, clock, 15)
    assert sse.queue.qsize() == 1 and sse_tr.queue.qsize() == 1
    alert = sse.queue.get_nowait()
    alert_tr = sse_tr.queue.get_nowait()
    assert alert is not None and alert_tr is not None
    assert "Measured 120.0 °C" in alert["detail"]
    assert "Ölçülen 120,0 °C" in alert_tr["detail"] and "eşik 110,0 °C" in alert_tr["detail"]
    assert alert["event"] == "alert" and alert["rule_id"] == "ALR-001"
    assert alert["signal"] == "did.COOLANT_TEMP"
    assert alert["class"] == "P1" and alert["severity"] == "critical" and alert["speak"] is True
    assert alert["value"] == 120.0 and alert["unit"] == "degC" and alert["device_id"] == "dev-a"
    assert alert["ts"].endswith("Z") and isinstance(alert["id"], int)
    msg = ws.queue.get_nowait()
    assert isinstance(msg, stream.AlertMessage) and msg.payloads["en"] == alert
    assert msg.payloads["tr"]["detail"] == alert_tr["detail"]
    text_tr = i18n.load("tr")["alerts"]["rule_text"]["ALR-001"]
    assert alert["text"] == alert_rules.ALERT_RULES_BY_ID["ALR-001"].text != text_tr
    assert alert_tr["text"] == msg.payloads["tr"]["text"] == text_tr
    listed = notifications.list_notifications(
        service.notifications_db, "operator", None, {}, 0, 50
    )["notifications"]
    assert len(listed) == 1
    row = listed[0]
    assert row["kind"] == "anomaly" and row["severity"] == "critical"
    assert row["rule_id"] == "ALR-001" and row["session_id"] is None and row["id"] == alert["id"]
    assert "120.0 °C" in row["body"] and "110.0 °C" in row["body"]
    listed_tr = notifications.list_notifications(
        service.notifications_db, "operator", None, {}, 0, 50, locale="tr"
    )["notifications"]
    assert row["title"] == alert["text"] and listed_tr[0]["title"] == text_tr
    body_tr = listed_tr[0]["body"]
    assert "Ölçülen 120,0 °C" in body_tr and "eşik 110,0 °C" in body_tr
    assert (
        notifications.render_alert_body(
            "anomaly_absent", {"signal": "coolant temp", "sustain_s": 10.0}, "en"
        )
        == "No valid reading of coolant temp for 10 s."
    )
    assert (
        notifications.render_alert_body(
            "anomaly_absent", {"signal": "coolant temp", "sustain_s": 10.0}, "tr"
        )
        == "10 sn boyunca geçerli coolant temp okuması alınamadı."
    )
    run_hot(service, clock, 12, coolant=90.0)
    clear = sse.queue.get_nowait()
    assert clear is not None
    assert clear["event"] == "clear" and clear["id"] == alert["id"] and clear["speak"] is False
    assert clear["reason"] == "recovered"
    assert (
        len(
            notifications.list_notifications(service.notifications_db, "o", None, {}, 0, 50)[
                "notifications"
            ]
        )
        == 1
    )


def _mqtt_events(tmp_path: Path, live_values: dict, state: dict, seconds: int) -> list[str]:
    """Rule ids that fire when `live_values` arrive one message each, plus a `state` per second."""
    hub = stream.LiveHub("mqtt")
    service, clock = make_service(tmp_path, hub)
    hub.taps.append(service.on_batch)
    sse = service.subscribe(None)
    assert sse is not None
    ingest = mqtt_live.LiveIngest(mqtt_live.LiveCache(), hub)
    for _ in range(seconds):
        clock.t += 1.0
        for name, value in live_values.items():
            payload = json.dumps({"ts": int(clock.t * 1000), "value": value}).encode()
            assert ingest.handle(mqtt_topics.live_topic("raspi", name), payload)
        assert ingest.handle(mqtt_topics.state_topic("raspi"), json.dumps(state).encode())
        service.tick()
    events = [sse.queue.get_nowait() for _ in range(sse.queue.qsize())]
    return [e["rule_id"] for e in events if e is not None and e["event"] == "alert"]


def test_mqtt_state_does_not_hide_a_silent_engine_speed(tmp_path: Path) -> None:
    speed = {"Vehicle.Speed": 60.0}
    last_state = {**speed, "Vehicle.Powertrain.CombustionEngine.Speed": 3000}
    assert _mqtt_events(tmp_path, speed, last_state, 15) == ["ALR-004"]


def test_mqtt_invalid_battery_value_raises_no_alert(tmp_path: Path) -> None:
    values = {
        "Vehicle.Motorcycle.Validity.BatteryVoltage": False,
        "Vehicle.Powertrain.CombustionEngine.Speed": 3000,
        "Vehicle.Speed": 60.0,
        "Vehicle.LowVoltageBattery.CurrentVoltage": 0.0,  # an INVALID frame carries 0
    }
    assert _mqtt_events(tmp_path, values, values, 60) == []


@pytest.mark.parametrize("step", [-3600.0, 3600.0])
def test_a_wall_clock_step_does_not_disturb_the_rules(tmp_path: Path, step: float) -> None:
    clock, wall = Clock(), Clock()
    service = AlertService(tmp_path / "notifications.sqlite", None, clock, wall)
    sse = service.subscribe(None)
    assert sse is not None
    run_hot(service, clock, 5)
    wall.t += step  # NTP corrects the server in the middle of the debounce
    run_hot(service, clock, 10)
    alert = sse.queue.get_nowait()
    assert alert is not None and alert["rule_id"] == "ALR-001"
    assert alert["ts"] == live.iso_utc(wall.t)
    assert service._engine("dev-a").ride_count == 1


def test_the_engine_clock_is_monotonic(tmp_path: Path) -> None:
    assert AlertService(tmp_path / "n.sqlite").clock is time.monotonic


def test_devices_have_separate_engines(tmp_path: Path) -> None:
    service, clock = make_service(tmp_path)
    sse = service.subscribe(None)
    assert sse is not None
    for _ in range(15):
        clock.t += 1.0
        service.on_batch(hot())  # dev-a overheats
        service.on_batch(
            batch(
                sig("ENGINE_SPEED", 3000),
                sig("VEHICLE_SPEED", 40),
                sig("COOLANT_TEMP", 90),
                device="dev-b",
            )
        )
    assert sse.queue.qsize() == 1
    item = sse.queue.get_nowait()
    assert item is not None and item["device_id"] == "dev-a"


def test_sse_scope_filters_devices(tmp_path: Path) -> None:
    service, clock = make_service(tmp_path)
    mine = service.subscribe(frozenset({"dev-a"}))
    other = service.subscribe(frozenset({"dev-b"}))
    empty = service.subscribe(frozenset())
    assert mine and other and empty
    run_hot(service, clock, 15)
    assert mine.queue.qsize() == 1
    assert other.queue.qsize() == 0 and empty.queue.qsize() == 0


def test_unattributed_alerts_reach_only_all_scope(tmp_path: Path) -> None:
    service, clock = make_service(tmp_path)
    everyone = service.subscribe(None)
    scoped = service.subscribe(frozenset({"dev-a"}))
    assert everyone and scoped
    for _ in range(15):
        clock.t += 1.0
        service.on_batch(batch(sig("ENGINE_SPEED", 3000), sig("COOLANT_TEMP", 120), device=None))
    assert everyone.queue.qsize() == 1 and scoped.queue.qsize() == 0


def test_tick_clears_at_ride_end_and_survives_store_failure(tmp_path: Path) -> None:
    service, clock = make_service(tmp_path)
    service.notifications_db = tmp_path  # a directory: sqlite cannot open it
    sse = service.subscribe(None)
    assert sse is not None
    run_hot(service, clock, 15)
    assert service.store_errors == 1
    first = sse.queue.get_nowait()
    assert first is not None and first["id"] is None  # not stored, still pushed
    clock.t += 90.0
    service.tick()
    end = sse.queue.get_nowait()
    assert end is not None and end["event"] == "clear" and end["reason"] == "ride_end"


def test_subscriber_limit_and_close(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    subs = [service.subscribe(None) for _ in range(64)]
    assert all(subs) and service.subscribe(None) is None
    service.close()
    assert service.subscriber_count == 0
    assert subs[0] is not None and subs[0].queue.get_nowait() is None


def test_engine_count_is_bounded(tmp_path: Path) -> None:
    from vehicle_server.alerts import service as svc

    service, clock = make_service(tmp_path)
    for i in range(svc.MAX_ENGINES + 5):
        service.on_batch(batch(sig("COOLANT_TEMP", 90), device=f"d{i}"))
    assert len(service._engines) == svc.MAX_ENGINES


def test_tap_failure_does_not_break_the_hub() -> None:
    hub = stream.LiveHub()
    sub = hub.subscribe()

    def boom(_: StreamBatchDto) -> None:
        raise RuntimeError("x")

    hub.taps.append(boom)
    hub.publish(hot())
    assert sub.queue.qsize() == 1


# ------------------------------------------------------------------ mock scenarios


def drive(scenario: str, seconds: float) -> list[dict]:
    """Runs the mock through the service with a clock that follows the mock's 50 Hz ticks."""
    import tempfile

    service, clock = make_service(Path(tempfile.mkdtemp()))
    sse = service.subscribe(None)
    assert sse is not None
    mock = MockCanStreamer(scenario=scenario, device_id="demo-bike")
    for i in range(int(seconds * 50)):
        clock.t += 0.02
        service.on_batch(mock.generate_synthetic_batch(i))
        if i % 50 == 0:
            service.tick()
    out = []
    while not sse.queue.empty():
        item = sse.queue.get_nowait()
        assert item is not None
        out.append(item)
    return out


def test_scenarios_are_declared() -> None:
    assert SCENARIOS == ("normal", "overheat", "weak-charging", "dropout")
    with pytest.raises(ValueError):
        MockCanStreamer(scenario="meltdown")


def test_normal_scenario_never_alerts() -> None:
    assert drive("normal", 420) == []


@pytest.mark.parametrize(
    ("scenario", "rule", "within"),
    [("overheat", "ALR-001", 45), ("weak-charging", "ALR-002", 60), ("dropout", "ALR-004", 25)],
)
def test_scenario_fires_its_rule_then_clears(scenario: str, rule: str, within: float) -> None:
    events = [e for e in drive(scenario, 120) if e["rule_id"] == rule]
    assert [e["event"] for e in events] == ["alert", "clear"]
    assert events[0]["device_id"] == "demo-bike"
    assert events[0]["ts"] < events[1]["ts"]


def test_overheat_only_fires_the_overheat_rule_as_p1() -> None:
    events = drive("overheat", 120)
    assert {e["rule_id"] for e in events if e["event"] == "alert"} <= {"ALR-001", "ALR-005"}
    assert any(e["rule_id"] == "ALR-001" and e["speak"] for e in events)


# ------------------------------------------------------------------ notifications / migration


def test_old_database_gets_the_rule_id_column(tmp_path: Path) -> None:
    db = tmp_path / "notifications.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE notifications (id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT, "
        "session_id TEXT, kind TEXT NOT NULL, fault_id TEXT, severity TEXT NOT NULL, "
        "title TEXT NOT NULL, body TEXT NOT NULL, created_utc TEXT NOT NULL, "
        "dedupe_key TEXT NOT NULL UNIQUE);"
        "INSERT INTO notifications (device_id, kind, severity, title, body, created_utc, "
        "dedupe_key) VALUES ('d', 'outlook', 'info', 't', 'b', '2026-01-01T00:00:00Z', 'k');"
    )
    conn.commit()
    conn.close()
    rows = notifications.list_notifications(db, "operator", None, {}, 0, 10)["notifications"]
    assert rows[0]["rule_id"] is None
    draft = notifications.Draft("anomaly", "warning", "t", "b", rule_id="ALR-004")
    assert notifications.add_anomaly(db, "d", draft, "x1") is not None
    assert notifications.add_anomaly(db, "d", draft, "x1") is None  # idempotent key
    assert notifications.add_anomaly(db, "d", draft, "x2") is not None


# ------------------------------------------------------------------ replay


class FakeInputs:
    def __init__(self, series: dict[str, Series]) -> None:
        self._series = series

    def series(self, name: str) -> Series | None:
        return self._series.get(name)


def test_replay_inputs_matches_the_live_engine() -> None:
    times = list(range(0, 60_000, 1000))
    fake = FakeInputs(
        {
            "did.ENGINE_SPEED": Series(times, [3000.0] * len(times)),
            "did.COOLANT_TEMP": Series(times, [120.0] * len(times)),
        }
    )
    result = replay.replay_inputs(fake)  # type: ignore[arg-type]
    assert [(e.kind, e.rule_id) for e in result.events] == [("alert", "ALR-001")]
    assert replay.replay_inputs(FakeInputs({})).events == []  # type: ignore[arg-type]


@pytest.fixture
def server_settings(tmp_path: Path) -> Settings:
    entries, readers = parse_device_entries(f"dev-a = {TOK_A}\n")
    return Settings(
        data_dir=tmp_path / "data",
        api_token=OP,
        max_upload_mb=100,
        device_tokens=entries,
        reader_ids=readers,
    )


def anomalies(settings: Settings) -> list[dict]:
    rows = notifications.list_notifications(
        settings.notifications_db_path, "operator", None, {}, 0, 100
    )["notifications"]
    return [r for r in rows if r["kind"] == "anomaly"]


def test_ingest_stores_anomaly_notifications_and_replay_is_idempotent(
    server_settings: Settings, tmp_path: Path
) -> None:
    zip_path = build(tmp_path / "w", True, date(2026, 1, 1), "weak-charging")
    result = ingest_path(zip_path, server_settings, device_id="dev-a")
    assert "alerts" not in result.report  # no error recorded
    rows = anomalies(server_settings)
    low = [r for r in rows if r["rule_id"] == "ALR-002"]
    assert len(low) == 1
    assert low[0]["session_id"] == result.session_id and low[0]["severity"] == "critical"
    # a notification rebuild keeps the anomaly rows, a second replay adds nothing
    notifications.generate_for_session(server_settings, result.session_id)
    again = replay.replay_session(server_settings, result.session_id)
    assert again.stored == 0
    assert len(anomalies(server_settings)) == len(rows)


def test_replay_skips_alerts_already_raised_live(server_settings: Settings, tmp_path: Path) -> None:
    zip_path = build(tmp_path / "w", True, date(2026, 1, 1), "weak-charging")
    first = ingest_path(zip_path, server_settings, device_id="dev-a")
    dry = replay.replay_session(server_settings, first.session_id, store=False)
    assert dry.alerts
    # wipe the stored replay rows, add a live one near the same wall-clock time
    conn = sqlite3.connect(server_settings.notifications_db_path)
    conn.execute("DELETE FROM notifications WHERE kind = 'anomaly'")
    conn.commit()
    conn.close()
    from vehicle_server import index

    row = index.get_session(server_settings.index_db_path, first.session_id)
    assert row is not None and row.created_utc
    started = replay._parse_utc(row.created_utc)
    assert started is not None
    low = next(a for a in dry.alerts if a.rule_id == "ALR-002")
    from datetime import timedelta

    when = (started + timedelta(seconds=low.ts + 5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    notifications.add_anomaly(
        server_settings.notifications_db_path,
        "dev-a",
        notifications.Draft("anomaly", "critical", "t", "b", rule_id="ALR-002"),
        "live-1",
        created_utc=when,
    )
    res = replay.replay_session(server_settings, first.session_id)
    assert res.skipped_live == 1
    assert not [
        r for r in anomalies(server_settings) if r["rule_id"] == "ALR-002" and r["session_id"]
    ]


def test_replay_failure_never_fails_ingest(
    server_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("replay broke")

    monkeypatch.setattr(replay, "replay_session", boom)
    result = ingest_path(
        build(tmp_path / "b", True, date(2026, 1, 2), "baseline"),
        server_settings,
        device_id="dev-a",
    )
    assert result.created and "RuntimeError" in result.report["alerts"]["error"]


def test_cli_alerts_replay(
    server_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(server_settings.data_dir))
    monkeypatch.setenv("VEHICLE_API_TOKEN", OP)
    res = ingest_path(
        build(tmp_path / "w", True, date(2026, 1, 3), "weak-charging"),
        server_settings,
        device_id="dev-a",
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["alerts", "replay", res.session_id, "--dry-run"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "ALR-002" in out and "alert" in out
    with pytest.raises(SystemExit) as exc:
        cli.main(["alerts", "replay", "20200101-000000-dead"])
    assert exc.value.code != 0
    with pytest.raises(SystemExit):
        cli.main(["alerts", "replay"])


# ------------------------------------------------------------------ HTTP: SSE and WS


def test_stream_requires_auth_and_is_documented(server_settings: Settings) -> None:
    app = create_app(server_settings)
    client = TestClient(app)
    assert client.get("/alerts/stream").status_code == 401
    assert client.get("/alerts/stream", headers={"Authorization": "Bearer nope"}).status_code == 401
    op = app.openapi()["paths"]["/alerts/stream"]["get"]["responses"]["200"]
    assert "text/event-stream" in op["content"]


@pytest.fixture
def live_server(server_settings: Settings):
    app = create_app(server_settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    box: dict = {}

    async def main() -> None:
        box["loop"] = asyncio.get_running_loop()
        await server.serve()

    thread = threading.Thread(target=lambda: asyncio.run(main()), daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield app, box["loop"], f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def test_sse_stream_end_to_end(live_server) -> None:
    app, loop, base = live_server
    service: AlertService = app.state.alert_service
    clock = Clock()
    service.clock = clock

    def feed() -> None:
        for _ in range(15):
            clock.t += 1.0
            service.on_batch(hot())

    lines: list[str] = []
    with httpx.Client(timeout=10) as client:
        with client.stream(
            "GET", base + "/alerts/stream", headers={"Authorization": f"Bearer {OP}"}
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            it = resp.iter_lines()
            assert next(it) == ": heartbeat"
            loop.call_soon_threadsafe(feed)
            for line in it:
                lines.append(line)
                if line.startswith("data:"):
                    break
    assert "event: alert" in lines
    data = json.loads(lines[-1][len("data: ") :])
    assert data["rule_id"] == "ALR-001" and data["speak"] is True


def test_sse_device_token_sees_only_own_device(live_server) -> None:
    app, loop, base = live_server
    service: AlertService = app.state.alert_service
    clock = Clock()
    service.clock = clock

    def feed() -> None:
        for _ in range(15):
            clock.t += 1.0
            service.on_batch(hot())  # dev-a

    with httpx.Client(timeout=10) as client:
        with client.stream(
            "GET", base + "/alerts/stream", headers={"Authorization": f"Bearer {TOK_A}"}
        ) as resp:
            it = resp.iter_lines()
            assert next(it) == ": heartbeat"
            loop.call_soon_threadsafe(feed)
            got = None
            for line in it:
                if line.startswith("data:"):
                    got = [line]
                    break
    assert got and json.loads(got[0][6:])["device_id"] == "dev-a"


def test_event_stream_heartbeat_and_disconnect(tmp_path: Path) -> None:
    from vehicle_server import alerts_api

    service, _ = make_service(tmp_path)
    sub = service.subscribe(None)
    assert sub is not None

    async def gone() -> bool:
        return True

    async def collect() -> list[str]:
        return [f async for f in alerts_api.event_stream(service, sub, gone, heartbeat_s=0.01)]

    frames = asyncio.run(collect())
    assert frames == [alerts_api.HEARTBEAT_FRAME]
    assert service.subscriber_count == 0


def test_ws_live_carries_alert_messages(server_settings: Settings) -> None:
    app = create_app(server_settings)
    with TestClient(app) as client, client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "hello", "token": OP}))
        assert json.loads(ws.receive_text())["type"] == "heartbeat"
        service: AlertService = app.state.alert_service
        clock = Clock()
        service.clock = clock

        def feed() -> None:
            for _ in range(15):
                clock.t += 1.0
                service.on_batch(hot())

        client.portal.call(feed)
        for _ in range(40):
            msg = json.loads(ws.receive_text())
            if msg["type"] == "alert":
                break
        assert msg["type"] == "alert"
        assert msg["payload"]["event"] == "alert" and msg["payload"]["rule_id"] == "ALR-001"


def _first_alert(ws: Any) -> dict[str, Any]:
    for _ in range(40):
        msg = json.loads(ws.receive_text())
        if msg["type"] == "alert":
            payload: dict[str, Any] = msg["payload"]
            return payload
    raise AssertionError("no alert message")


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_ws_live_alert_text_follows_the_connection_locale(
    server_settings: Settings, locale: str
) -> None:
    app = create_app(server_settings)
    url = "/ws/live" if locale == "en" else f"/ws/live?locale={locale}"
    with TestClient(app) as client, client.websocket_connect(url) as ws:
        ws.send_text(json.dumps({"type": "hello", "token": OP}))
        assert json.loads(ws.receive_text())["type"] == "heartbeat"
        service: AlertService = app.state.alert_service
        clock = Clock()
        service.clock = clock

        def feed() -> None:
            for _ in range(15):
                clock.t += 1.0
                service.on_batch(hot())

        client.portal.call(feed)
        detail = _first_alert(ws)["detail"]
    expected = notifications.render_alert_body(
        "anomaly_measured", {"value": 120.0, "unit": "degC", "threshold": 110.0}, locale
    )
    assert detail == expected


def test_ws_live_rejects_an_unknown_locale(server_settings: Settings) -> None:
    app = create_app(server_settings)
    with TestClient(app) as client, client.websocket_connect("/ws/live?locale=de") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 1008
