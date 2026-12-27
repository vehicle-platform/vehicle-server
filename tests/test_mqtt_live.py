"""D-109 live MQTT transport: topics, payloads, broker files, subscriber with a fake client."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import stat
from pathlib import Path

import pytest

from vehicle_server import mqtt_auth, mqtt_live
from vehicle_server import mqtt_topics as t
from vehicle_server.alerts.service import AlertService
from vehicle_server.api import create_app
from vehicle_server.cli import main
from vehicle_server.config import MqttEndpoint, parse_mqtt_url
from vehicle_server.stream import LiveHub


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


SIGNAL = "Vehicle.LowVoltageBattery.CurrentVoltage"  # a dbc2vss leaf of the pinned defs
SPEED = "Vehicle.Speed"
TOKENS = (("phone-1", "tok-phone"), ("raspi", "tok-raspi"))


def _j(**kw) -> bytes:
    return json.dumps(kw).encode()


# --- topics and payloads ---------------------------------------------------------------


def test_known_signals_come_from_defs() -> None:
    names = t.known_signals()
    assert SIGNAL in names
    assert all(n.startswith("Vehicle.") for n in names)


def test_parse_live_topic() -> None:
    p = t.parse_topic(t.live_topic("raspi", SIGNAL))
    assert p == t.ParsedTopic("raspi", "live", SIGNAL)
    assert t.parse_topic(t.health_topic("raspi")).kind == "health"
    assert t.parse_topic(t.state_topic("raspi")).kind == "state"


@pytest.mark.parametrize(
    "topic",
    [
        "other/raspi/health",
        "vehicle/raspi",
        "vehicle/raspi/live",  # no signal
        "vehicle/raspi/live/Vehicle.Invented.Name",  # not in defs
        "vehicle/raspi/live/Vehicle.Speed/extra",
        "vehicle/raspi/health/x",
        "vehicle/raspi/command",
        "vehicle/bad id/health",
        "vehicle/+/health",
    ],
)
def test_parse_topic_rejects(topic: str) -> None:
    with pytest.raises(t.TopicError):
        t.parse_topic(topic)


def test_live_payload() -> None:
    assert t.parse_live_payload(_j(ts=1700000000000, value=12.5)) == (1700000000000, 12.5)
    assert t.parse_live_payload(_j(ts=1, value=True)) == (1, True)
    assert t.parse_live_payload(_j(ts=1, value="ON")) == (1, "ON")


@pytest.mark.parametrize(
    "payload",
    [
        b"not json",
        b"[1]",
        _j(value=1),
        _j(ts=1),
        _j(ts="1", value=1),
        _j(ts=True, value=1),
        _j(ts=-1, value=1),
        _j(ts=1, value=None),
        _j(ts=1, value=[1]),
        b'{"ts": 1, "value": NaN}',
        b"x" * (t.MAX_PAYLOAD_BYTES + 1),
    ],
)
def test_live_payload_rejects(payload: bytes) -> None:
    with pytest.raises(t.PayloadError):
        t.parse_live_payload(payload)


def test_state_payload() -> None:
    assert t.parse_state_payload(json.dumps({SIGNAL: 12.1}).encode()) == {SIGNAL: 12.1}
    with pytest.raises(t.PayloadError):
        t.parse_state_payload(json.dumps({"Vehicle.Nope": 1}).encode())


def test_health_payload_passthrough() -> None:
    assert t.parse_health_payload(b'{"W1_KEY_ON": {"ok": true}}') == {"W1_KEY_ON": {"ok": True}}
    with pytest.raises(t.PayloadError):
        t.parse_health_payload(b"3")


# --- broker file rendering --------------------------------------------------------------


def test_render_passwd() -> None:
    text = mqtt_auth.render_passwd("op-token", TOKENS)
    assert text.splitlines() == ["operator:op-token", "phone-1:tok-phone", "raspi:tok-raspi"]


def test_render_acl_device_publishes_only_under_own_tree() -> None:
    acl = mqtt_auth.render_acl("op-token", TOKENS)
    assert "user phone-1\ntopic write vehicle/phone-1/#\n" in acl
    assert "user raspi\ntopic write vehicle/raspi/#\n" in acl
    assert "user operator\ntopic read vehicle/#\n" in acl
    # no device block grants read, and no topic line precedes the first user line
    assert "topic readwrite" not in acl
    body = [ln for ln in acl.splitlines() if ln and not ln.startswith("#")]
    assert body[0].startswith("user ")
    assert not any(ln.startswith("topic write vehicle/#") for ln in body)


def test_render_without_operator_token() -> None:
    assert "operator" not in mqtt_auth.render_passwd(None, TOKENS)
    assert "operator" not in mqtt_auth.render_acl(None, TOKENS)


def test_render_rejects_unusable_secret() -> None:
    with pytest.raises(mqtt_auth.MqttAuthError):
        mqtt_auth.render_passwd("a\nb", ())


def test_write_broker_files_mode_and_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    tokens = tmp_path / "tokens"
    tokens.write_text("phone-1 = tok-phone\n")
    monkeypatch.setenv("VEHICLE_API_TOKEN", "op-token")
    monkeypatch.setenv("VEHICLE_DEVICE_TOKENS_FILE", str(tokens))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        main(["mqtt-render", "--out", str(out)])
    assert exc.value.code == 0
    assert (out / "passwd.plain").read_text().splitlines() == [
        "operator:op-token",
        "phone-1:tok-phone",
    ]
    assert stat.S_IMODE((out / "acl").stat().st_mode) == 0o600
    assert "tok-phone" not in capsys.readouterr().out


def test_write_broker_files_needs_a_credential(tmp_path: Path) -> None:
    with pytest.raises(mqtt_auth.MqttAuthError):
        mqtt_auth.write_broker_files(tmp_path, None, ())
    with pytest.raises(mqtt_auth.MqttAuthError):
        mqtt_auth.write_broker_files(tmp_path, None, TOKENS[:1], frozenset({"phone-1"}))


def test_reader_device_gets_no_broker_login(tmp_path: Path, monkeypatch) -> None:
    """A `reader` never uploads (auth.py), so it must not be able to publish either."""
    tokens = tmp_path / "tokens"
    tokens.write_text("raspi = tok-raspi\nanalyzer = tok-analyzer reader\n")
    monkeypatch.setenv("VEHICLE_API_TOKEN", "op-token")
    monkeypatch.setenv("VEHICLE_DEVICE_TOKENS_FILE", str(tokens))
    with pytest.raises(SystemExit):
        main(["mqtt-render", "--out", str(tmp_path)])
    for name in ("passwd.plain", "acl"):
        text = (tmp_path / name).read_text()
        assert "raspi" in text and "analyzer" not in text


@pytest.mark.parametrize("name", ["mosquitto.conf", "tls.conf"])
def test_client_id_rule_follows_every_listener(name: str) -> None:
    """Per-listener option: above the first `listener` it opens a second one on 1883."""
    path = Path(__file__).parents[1] / "deploy" / "mosquitto" / name
    options = [ln.split() for ln in path.read_text().splitlines() if ln and ln[0] != "#"]
    keys = [o[0] for o in options]
    assert keys.count("listener") == 1
    assert keys.index("use_username_as_clientid") > keys.index("listener")


# --- url -------------------------------------------------------------------------------


def test_parse_mqtt_url() -> None:
    assert parse_mqtt_url("mqtt://mosquitto") == MqttEndpoint("mosquitto", 1883, False)
    assert parse_mqtt_url("mqtts://h.example:9999") == MqttEndpoint("h.example", 9999, True)
    with pytest.raises(ValueError):
        parse_mqtt_url("http://x")


# --- ingest and subscriber ---------------------------------------------------------------


def test_ingest_stores_publishes_and_rejects() -> None:
    cache = mqtt_live.LiveCache()
    hub = LiveHub("mqtt")
    sub = hub.subscribe()
    ing = mqtt_live.LiveIngest(cache, hub)

    assert ing.handle(t.live_topic("raspi", SIGNAL), _j(ts=2000, value=12.4))
    batch = sub.queue.get_nowait()
    assert batch.device_id == "raspi"
    assert (batch.signals[0].name, batch.signals[0].value) == (SIGNAL, 12.4)
    assert batch.signals[0].timestamp_us == 2_000_000
    assert cache.snapshot("raspi") == {SIGNAL: {"ts": 2000, "value": 12.4}}

    # an older sample neither overwrites the cache nor reaches the stream
    assert ing.handle(t.live_topic("raspi", SIGNAL), _j(ts=1000, value=1.0))
    assert cache.snapshot("raspi")[SIGNAL]["value"] == 12.4
    assert sub.queue.empty()

    assert not ing.handle("vehicle/raspi/live/Vehicle.Made.Up", _j(ts=1, value=1))
    assert not ing.handle(t.live_topic("raspi", SIGNAL), b"garbage")
    assert ing.rejected == 2 and ing.accepted == 2


COOLANT = "Vehicle.Powertrain.CombustionEngine.EngineCoolant.Temperature"
COOLANT_FLAG = "Vehicle.Motorcycle.Validity.CoolantTemp"
RPM = "Vehicle.Powertrain.CombustionEngine.Speed"
RPM_FLAG = "Vehicle.Motorcycle.Validity.EngineSpeed"


def test_validity_flag_arrives_in_its_own_message() -> None:
    assert t.validity_companions()[COOLANT] == COOLANT_FLAG
    hub = LiveHub()
    seen: list[tuple[str, bool]] = []
    hub.taps.append(lambda batch: seen.extend((s.name, s.is_valid) for s in batch.signals))
    ingest = mqtt_live.LiveIngest(mqtt_live.LiveCache(), hub)

    def send(ts: int, name: str, value: object) -> None:
        assert ingest.handle(f"vehicle/pi/live/{name}", _j(ts=ts, value=value))

    send(1, COOLANT, 90.0)  # no flag received yet
    send(2, COOLANT_FLAG, False)
    send(3, COOLANT, -40.0)
    send(4, RPM, 2000)  # another signal is not affected
    send(5, COOLANT, -40.0)  # the flag stays in force
    send(6, COOLANT_FLAG, True)
    send(7, COOLANT, 91.0)
    values = [v for v in seen if v[0] != COOLANT_FLAG]
    assert values == [
        (COOLANT, True),
        (COOLANT, False),
        (RPM, True),
        (COOLANT, False),
        (COOLANT, True),
    ]
    seen.clear()
    assert ingest.handle("vehicle/pi/state", _j(**{COOLANT: -40.0, COOLANT_FLAG: False}))
    assert (COOLANT, False) in seen


def test_engine_speed_dropout_over_mqtt_raises_the_alert(tmp_path: Path) -> None:
    """The bus frame keeps coming with the VALID bit off: the held value must not count."""
    now = [1000.0]
    hub = LiveHub()
    service = AlertService(tmp_path / "notifications.sqlite", hub, lambda: now[0])
    hub.taps.append(service.on_batch)
    alerts = service.subscribe(None)
    assert alerts is not None
    ingest = mqtt_live.LiveIngest(mqtt_live.LiveCache(), hub)
    speed = next(p for p, can in t._can_names().items() if can == "VEHICLE_SPEED")

    def ride(seconds: int, rpm_valid: bool) -> None:
        for _ in range(seconds * 2):
            now[0] += 0.5
            for name, value in ((speed, 50.0), (RPM_FLAG, rpm_valid), (RPM, 3000)):
                ingest.handle(f"vehicle/pi/live/{name}", _j(ts=int(now[0] * 1000), value=value))

    ride(10, rpm_valid=True)
    assert alerts.queue.empty()
    ride(10, rpm_valid=False)
    event = alerts.queue.get_nowait()
    assert event is not None and event["signal"] == "did.ENGINE_SPEED"
    assert event["event"] == "alert"


def test_ingest_health_and_state() -> None:
    cache = mqtt_live.LiveCache()
    ing = mqtt_live.LiveIngest(cache)
    assert ing.handle(t.health_topic("raspi"), b'{"W3_WARM_IDLE": {"n": 1}}')
    assert cache.health["raspi"][1] == {"W3_WARM_IDLE": {"n": 1}}
    assert ing.handle(t.state_topic("raspi"), json.dumps({SIGNAL: 12.0}).encode())
    assert cache.snapshot("raspi")[SIGNAL]["value"] == 12.0
    assert not ing.handle(t.state_topic("raspi"), b'{"Vehicle.Nope": 1}')


def _state(**values: object) -> bytes:
    return json.dumps({SIGNAL if k == "battery" else SPEED: v for k, v in values.items()}).encode()


def test_state_passes_on_only_changed_values() -> None:
    cache = mqtt_live.LiveCache()
    hub = LiveHub("mqtt")
    sub = hub.subscribe()
    ing = mqtt_live.LiveIngest(cache, hub)
    assert ing.handle(t.live_topic("raspi", SIGNAL), _j(ts=2000, value=12.4))
    sub.queue.get_nowait()

    # the battery did not send again, so it must not look like a new sample
    assert ing.handle(t.state_topic("raspi"), _state(battery=12.4, speed=50))
    assert [s.name for s in sub.queue.get_nowait().signals] == [SPEED]
    assert ing.handle(t.state_topic("raspi"), _state(battery=12.4, speed=50))
    assert sub.queue.empty()

    # a change the rate limit of the publisher skipped still arrives
    assert ing.handle(t.state_topic("raspi"), _state(battery=12.9, speed=50))
    assert sub.queue.get_nowait().signals[0].value == 12.9


def test_state_never_blocks_a_later_live_value() -> None:
    cache = mqtt_live.LiveCache()
    hub = LiveHub("mqtt")
    sub = hub.subscribe()
    ing = mqtt_live.LiveIngest(cache, hub)
    assert ing.handle(t.state_topic("raspi"), _state(battery=12.4))
    sub.queue.get_nowait()
    # stamped by a Pi whose clock is far behind the server's
    assert ing.handle(t.live_topic("raspi", SIGNAL), _j(ts=2000, value=12.6))
    assert sub.queue.get_nowait().signals[0].value == 12.6
    assert cache.snapshot("raspi")[SIGNAL] == {"ts": 2000, "value": 12.6}


def test_retained_state_seeds_the_cache_only() -> None:
    cache = mqtt_live.LiveCache()
    hub = LiveHub("mqtt")
    sub = hub.subscribe()
    ing = mqtt_live.LiveIngest(cache, hub)
    assert ing.handle(t.state_topic("raspi"), _state(battery=12.4), retained=True)
    assert cache.snapshot("raspi")[SIGNAL]["value"] == 12.4
    assert sub.queue.empty()  # it may be from yesterday's ride


@dataclasses.dataclass
class FakeMessage:
    topic: str
    payload: bytes
    retain: bool = False


class FakeClient:
    def __init__(self, messages: list[FakeMessage]) -> None:
        self.subscribed: list[tuple[str, int]] = []
        self._messages = messages

    async def subscribe(self, topic: str, qos: int = 0) -> None:
        self.subscribed.append((topic, qos))

    @property
    def messages(self):
        async def gen():
            for m in self._messages:
                yield m
            await asyncio.sleep(3600)  # stay connected until cancelled

        return gen()


def _factory(clients: list[FakeClient], attempts: list[int] | None = None):
    pending = list(clients)

    @contextlib.asynccontextmanager
    async def make():
        if attempts is not None:
            attempts.append(1)
        if not pending:
            raise ConnectionError("broker down")
        yield pending.pop(0)

    return make


@pytest.mark.anyio
async def test_subscriber_with_fake_client() -> None:
    client = FakeClient(
        [
            FakeMessage(t.state_topic("parked"), _state(battery=12.1), retain=True),
            FakeMessage(t.live_topic("raspi", SIGNAL), _j(ts=5, value=13.0)),
            FakeMessage("vehicle/raspi/live/Vehicle.Made.Up", _j(ts=5, value=1)),
        ]
    )
    cache = mqtt_live.LiveCache()
    hub = LiveHub("mqtt")
    sub = hub.subscribe()
    ing = mqtt_live.LiveIngest(cache, hub)
    async with mqtt_live.running_mqtt(_factory([client]), ing):
        for _ in range(100):
            if ing.rejected:
                break
            await asyncio.sleep(0.01)
    assert client.subscribed == [(p, 1) for p in t.SUBSCRIPTIONS]
    assert cache.snapshot("raspi")[SIGNAL]["value"] == 13.0
    assert ing.rejected == 1
    assert sub.queue.qsize() == 1 and sub.queue.get_nowait().device_id == "raspi"
    assert cache.snapshot("parked")[SIGNAL]["value"] == 12.1


@pytest.mark.anyio
async def test_subscriber_reconnects(monkeypatch) -> None:
    monkeypatch.setattr(mqtt_live, "RECONNECT_MIN_S", 0.01)
    attempts: list[int] = []
    ing = mqtt_live.LiveIngest(mqtt_live.LiveCache())
    async with mqtt_live.running_mqtt(_factory([], attempts), ing):
        await asyncio.sleep(0.15)
    assert len(attempts) >= 2


def test_disabled_without_url(settings) -> None:
    app = create_app(settings)
    assert app.state.live_hub.source == "none"


def test_url_selects_mqtt_source_and_conflicts_with_mock(settings, monkeypatch) -> None:
    monkeypatch.setattr(mqtt_live, "aiomqtt_factory", lambda *a: None)
    on = dataclasses.replace(settings, mqtt_url="mqtt://mosquitto:1883")
    assert create_app(on).state.live_hub.source == "mqtt"
    with pytest.raises(ValueError):
        create_app(dataclasses.replace(on, live_source="mock"))


def test_live_signals_carry_the_vss_unit() -> None:
    hub = LiveHub()
    units: list[tuple[str, str]] = []
    hub.taps.append(lambda batch: units.extend((s.name, s.unit) for s in batch.signals))
    ingest = mqtt_live.LiveIngest(mqtt_live.LiveCache(), hub)
    assert ingest.handle(f"vehicle/pi/live/{COOLANT}", _j(ts=1, value=90.0))
    assert ingest.handle(f"vehicle/pi/live/{COOLANT_FLAG}", _j(ts=2, value=True))
    assert ingest.handle("vehicle/pi/state", _j(**{RPM: 2000}))
    assert units == [(COOLANT, "Celsius"), (COOLANT_FLAG, ""), (RPM, "rpm")]
    assert t.unit("Vehicle.NotMapped") == ""
