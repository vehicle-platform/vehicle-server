"""The live transport against a real Mosquitto with the deployed config (D-109, ISSUES E-31 (6)).

Skipped unless VEHICLE_TEST_MQTT_PORT is set. The CI job `mqtt-broker` renders the broker files,
starts the compose service and runs this file; the credentials are the ones it was started with
(VEHICLE_API_TOKEN, VEHICLE_DEVICE_TOKENS_FILE with `raspi`, `other` and the reader `analyzer`).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import ssl
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest

from vehicle_server import mqtt_live
from vehicle_server import mqtt_topics as t
from vehicle_server.auth import OPERATOR, load_device_tokens

PORT = os.environ.get("VEHICLE_TEST_MQTT_PORT")
TLS_PORT = os.environ.get("VEHICLE_TEST_MQTT_TLS_PORT")
TLS_CA = os.environ.get("VEHICLE_TEST_MQTT_CA")
if PORT is None:
    pytest.skip("needs a running broker (VEHICLE_TEST_MQTT_PORT)", allow_module_level=True)

import aiomqtt  # noqa: E402

pytestmark = pytest.mark.anyio

HOST = "127.0.0.1"
SIGNAL = "Vehicle.LowVoltageBattery.CurrentVoltage"
OP_TOKEN = os.environ["VEHICLE_API_TOKEN"]
TOKENS = dict(load_device_tokens(Path(os.environ["VEHICLE_DEVICE_TOKENS_FILE"])))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _client(username: str, password: str, *, client_id: str | None = None, tls: bool = False):
    return aiomqtt.Client(
        hostname=HOST,
        port=int(TLS_PORT or 0) if tls else int(PORT or 0),
        username=username,
        password=password,
        identifier=client_id or username,
        protocol=aiomqtt.ProtocolVersion.V5,
        tls_context=ssl.create_default_context(cafile=TLS_CA) if tls else None,
        timeout=5,
    )


def _device(device_id: str, **kw):
    return _client(device_id, TOKENS[device_id], **kw)


@contextlib.asynccontextmanager
async def _server() -> AsyncIterator[mqtt_live.LiveIngest]:
    """The production subscriber with the production client."""
    ingest = mqtt_live.LiveIngest(mqtt_live.LiveCache())
    factory = mqtt_live.aiomqtt_factory(f"mqtt://{HOST}:{PORT}", OPERATOR, OP_TOKEN)
    async with mqtt_live.running_mqtt(factory, ingest):
        yield ingest


async def _until(condition: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, f"timed out: {what}"
        await asyncio.sleep(0.02)


def _live(value: float) -> bytes:
    return b'{"ts": %d, "value": %g}' % (int(time.time() * 1000), value)


def _value(ingest: mqtt_live.LiveIngest, device_id: str = "raspi") -> object:
    return ingest.cache.snapshot(device_id).get(SIGNAL, {}).get("value")


async def _publish_until_seen(client, ingest: mqtt_live.LiveIngest, value: float) -> None:
    """Live messages are not retained: repeat until the subscriber is up."""
    deadline = time.monotonic() + 5
    while _value(ingest) != value:
        assert time.monotonic() < deadline, "the server never saw the live value"
        await client.publish(t.live_topic("raspi", SIGNAL), _live(value), qos=1)
        await asyncio.sleep(0.05)


async def test_device_to_server_and_retained_state_after_a_restart() -> None:
    async with _device("raspi") as device:
        async with _server() as ingest:
            await _publish_until_seen(device, ingest, 12.5)
            await device.publish(t.health_topic("raspi"), b'{"window": "idle"}', qos=1)
            await _until(lambda: "raspi" in ingest.cache.health, "health")
            assert ingest.rejected == 0
        state = b'{"%s": 13.25}' % SIGNAL.encode()
        await device.publish(t.state_topic("raspi"), state, qos=1, retain=True)
    async with _server() as restarted:
        await _until(lambda: _value(restarted) == 13.25, "retained state")


async def test_device_cannot_publish_for_another_device_or_read() -> None:
    async with _server() as ingest, _device("raspi") as device, _device("other") as other:
        await _publish_until_seen(device, ingest, 1.0)
        with contextlib.suppress(aiomqtt.MqttError):  # MQTT 5 answers "not authorized"
            await other.publish(t.live_topic("raspi", SIGNAL), _live(99.0), qos=1)
        with contextlib.suppress(aiomqtt.MqttError):
            await other.subscribe("vehicle/#", qos=1)
        await _publish_until_seen(device, ingest, 2.0)
        assert _value(ingest) == 2.0
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.5):
                await anext(aiter(other.messages))


@pytest.mark.parametrize("tls", [False, True])
async def test_device_cannot_take_over_the_server_client_id(tls: bool) -> None:
    """Audit A-7, on every listener: the broker replaces a client id by the username."""
    if tls and TLS_PORT is None:
        pytest.skip("needs the TLS listener (VEHICLE_TEST_MQTT_TLS_PORT)")
    async with _client(OPERATOR, OP_TOKEN) as server:
        async with _device("other", client_id=OPERATOR, tls=tls):
            await asyncio.sleep(0.3)
        await server.subscribe("vehicle/+/health", qos=1)  # raises if it was disconnected


@pytest.mark.parametrize(
    ("username", "password"),
    [(OPERATOR, "wrong"), ("raspi", "wrong"), ("analyzer", TOKENS["analyzer"]), ("nobody", "x")],
)
async def test_login_refused(username: str, password: str) -> None:
    with pytest.raises(aiomqtt.MqttError):
        async with _client(username, password):
            pass
