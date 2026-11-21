"""PY-3 / T31: Hypothesis properties for the untrusted-input parsers.

Property: arbitrary input yields either the documented refusal (a 4xx / the module's own
error type) or a value satisfying the invariants, and never any other exception.
Example counts come from the Hypothesis profile registered in conftest.py (bounded in PR CI,
`HYPOTHESIS_PROFILE=deep` for the nightly-size run).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vehicle_server import ingest, mqtt_topics, ride_record
from vehicle_server.api import create_app
from vehicle_server.auth import (
    OPERATOR,
    DeviceTokensError,
    parse_device_entries,
    resolve_token,
)
from vehicle_server.config import Settings
from vehicle_server.ingest import InvalidSessionError

from .conftest import zip_fixture

pytestmark = pytest.mark.fuzz

ASCII_SID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{4}")
JSON_LEAF = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
JSON = st.recursive(
    JSON_LEAF,
    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=12), c, max_size=4),
)


# ---------------------------------------------------------------- session id


@given(st.text())
def test_session_id_regex_matches_exactly_the_ascii_grammar(text: str):
    assert bool(ingest.SESSION_ID_RE.match(text)) == bool(ASCII_SID.fullmatch(text))


@given(st.from_regex(ASCII_SID, fullmatch=True), st.sampled_from(["\n", " ", "\x00", "/", ".."]))
def test_session_id_with_any_suffix_is_refused(sid: str, suffix: str):
    assert ingest.SESSION_ID_RE.match(sid)
    assert not ingest.SESSION_ID_RE.match(sid + suffix)


# ---------------------------------------------------------------- meta.json


def _write_meta(tmp: Path, payload: bytes) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "meta.json").write_bytes(payload)
    return tmp


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.binary(max_size=400))
def test_load_meta_on_arbitrary_bytes(tmp_path_factory, payload: bytes):
    base = _write_meta(tmp_path_factory.mktemp("meta"), payload)
    try:
        meta = ingest._load_meta(base)
    except InvalidSessionError:
        return
    assert ASCII_SID.fullmatch(meta["session_id"])


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    session_id=JSON,
    app_version=JSON,
    created_utc=JSON,
    schema_version=JSON,
    extra=st.dictionaries(st.text(max_size=8), JSON, max_size=3),
)
def test_load_meta_enforces_the_free_text_charsets(
    tmp_path_factory, session_id, app_version, created_utc, schema_version, extra
):
    meta = {
        **extra,
        "session_id": session_id,
        "app_version": app_version,
        "created_utc": created_utc,
        "ble_schema_version": schema_version,
    }
    base = _write_meta(tmp_path_factory.mktemp("meta"), json.dumps(meta).encode())
    try:
        out = ingest._load_meta(base)
    except InvalidSessionError:
        return
    assert ASCII_SID.fullmatch(out["session_id"])
    if out.get("app_version") is not None:
        assert re.fullmatch(r"[A-Za-z0-9._+-]{1,64}", out["app_version"])
    if out.get("created_utc") is not None:
        assert re.fullmatch(r"[0-9T:.+Z -]{1,40}", out["created_utc"])
    version = out.get("ble_schema_version")
    assert version is None or (isinstance(version, int) and not isinstance(version, bool))


@given(st.integers(min_value=1, max_value=5000))
def test_deeply_nested_json_is_invalid_not_a_crash(depth: int):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "summary.json"
        path.write_bytes(b"[" * (depth * 20) + b"]" * (depth * 20))
        try:
            ingest._read_json_object(path, "summary.json")
        except InvalidSessionError:
            pass


# ---------------------------------------------------------------- device tokens file

_ID = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,20}", fullmatch=True)
_TOKEN = st.from_regex(r"[A-Za-z0-9_-]{1,40}", fullmatch=True)


@given(st.text(max_size=300))
def test_device_tokens_file_parser_never_crashes(text: str):
    try:
        entries, readers = parse_device_entries(text)
    except DeviceTokensError as exc:
        assert "SECRET" not in str(exc)
        return
    ids = [d for d, _ in entries]
    tokens = [t for _, t in entries]
    assert len(set(ids)) == len(ids) and len(set(tokens)) == len(tokens)
    assert OPERATOR not in ids
    assert readers <= set(ids)
    assert all(t and not any(c.isspace() for c in t) for t in tokens)


@given(
    st.lists(
        st.tuples(_ID, _TOKEN, st.booleans()),
        min_size=1,
        max_size=6,
        unique_by=(lambda t: t[0], lambda t: t[1]),
    ),
    st.text(alphabet="abcXYZ-_=. ", max_size=12),
)
def test_resolve_token_is_exact_match_only(rows, probe: str):
    rows = [r for r in rows if r[0] != OPERATOR]
    if not rows:
        return
    text = "\n".join(f"{d} = {t}{' reader' if r else ''}" for d, t, r in rows)
    entries, _ = parse_device_entries(text)
    for device, token, _ in rows:
        assert resolve_token(token, None, entries) == device
    known = {t for _, t, _ in rows}
    expected = next((d for d, t, _ in rows if t == probe), None)
    assert resolve_token(probe, None, entries) == (expected if probe else None)
    if probe not in known:
        assert resolve_token(probe, "op", entries) in (None, OPERATOR)


# ---------------------------------------------------------------- MQTT topics and payloads


@given(st.text(max_size=120))
def test_parse_topic_total(topic: str):
    try:
        parsed = mqtt_topics.parse_topic(topic, frozenset({"Vehicle.Speed"}))
    except mqtt_topics.TopicError:
        return
    assert parsed.device_id and "/" not in parsed.device_id


@given(st.binary(max_size=300))
def test_payload_parsers_total(payload: bytes):
    for parse in (
        mqtt_topics.parse_live_payload,
        mqtt_topics.parse_health_payload,
        lambda p: mqtt_topics.parse_state_payload(p, frozenset({"Vehicle.Speed"})),
    ):
        try:
            parse(payload)
        except mqtt_topics.PayloadError:
            pass


@given(st.integers(min_value=1, max_value=4000))
def test_deeply_nested_mqtt_payload_is_a_payload_error(depth: int):
    payload = b"[" * (depth * 10) + b"]" * (depth * 10)
    try:
        mqtt_topics.parse_health_payload(payload)
    except mqtt_topics.PayloadError:
        pass


@given(
    st.floats(allow_nan=True, allow_infinity=True)
    | st.integers(min_value=-(10**30), max_value=10**30)
)
def test_live_value_must_be_finite(value):
    payload = json.dumps({"ts": 1, "value": value}, allow_nan=True).encode()
    try:
        _, out = mqtt_topics.parse_live_payload(payload)
    except mqtt_topics.PayloadError:
        assert isinstance(value, float) and not math.isfinite(value)
        return
    assert not isinstance(out, float) or math.isfinite(out)


# ---------------------------------------------------------------- ride-record codec

_NAMES = sorted(ride_record.RECORDS)


@given(
    st.sampled_from(_NAMES),
    st.integers(min_value=0, max_value=ride_record.COUNTER_MAX),
    st.booleans(),
    st.data(),
)
def test_ride_record_encode_decode_roundtrip(name: str, counter: int, closed: bool, data):
    sigs = ride_record.signals(name)
    values = {
        s: data.draw(st.none() | st.floats(allow_nan=True, allow_infinity=True, width=64))
        for s in sigs
    }
    blob = ride_record.encode(name, values, counter=counter, closed=closed)
    decoded = ride_record.decode(name, blob)
    assert len(blob) == ride_record.RECORDS[name]["length"]
    assert decoded.counter == counter and decoded.closed is closed
    assert ride_record.encode(name, values, counter=counter, closed=closed) == blob
    if not closed:
        assert all(v is None for v in decoded.values.values())
    assert all(v is None or math.isfinite(v) for v in decoded.values.values())
    # re-encoding the decoded physical values reproduces the same bytes (idempotent)
    again = ride_record.encode(name, decoded.values, counter=counter, closed=closed)
    assert again == blob


@given(st.sampled_from(_NAMES), st.binary(max_size=64))
def test_ride_record_decode_total(name: str, data: bytes):
    try:
        ride_record.decode(name, data)
    except ValueError:
        assert len(data) != ride_record.RECORDS[name]["length"]


# ---------------------------------------------------------------- query parameters


@pytest.fixture(scope="module")
def populated(tmp_path_factory) -> tuple[TestClient, str]:
    tmp = tmp_path_factory.mktemp("prop-api")
    fixtures = Path(__file__).parent / "fixtures"
    app = create_app(Settings(data_dir=tmp / "data", api_token="t", max_upload_mb=100))
    client = TestClient(app)
    blob = zip_fixture(fixtures / "v4_gps_session", tmp / "s.zip").read_bytes()
    resp = client.post(
        "/sessions", headers={"Authorization": "Bearer t"}, files={"archive": ("s.zip", blob)}
    )
    assert resp.status_code == 201
    return client, resp.json()["session_id"]


_QUERY_ROUTES = ["series", "stats", "track", "report", "summary", "bringup"]
_PARAM = st.text(max_size=60) | st.integers(min_value=-(10**12), max_value=10**12).map(str)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
@given(
    route=st.sampled_from(_QUERY_ROUTES),
    params=st.dictionaries(
        st.sampled_from(
            [
                "signals",
                "max_points",
                "from_ms",
                "to_ms",
                "start_ms",
                "end_ms",
                "color",
                "gate",
                "format",
                "min_heading_speed_mps",
            ]
        ),
        _PARAM,
        max_size=4,
    ),
)
def test_session_query_params_are_4xx_or_valid(populated, route: str, params: dict):
    client, sid = populated
    resp = client.get(
        f"/sessions/{sid}/{route}", params=params, headers={"Authorization": "Bearer t"}
    )
    assert resp.status_code < 500, (route, params, resp.text[:200])
    assert "Traceback" not in resp.text


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
@given(sid=st.text(max_size=80))
def test_arbitrary_session_ids_are_404_never_a_path_escape(populated, sid: str):
    client, _ = populated
    for route in ("report", "series", "summary"):
        resp = client.get(
            f"/sessions/{quote(sid, safe='')}/{route}", headers={"Authorization": "Bearer t"}
        )
        assert resp.status_code in (404, 405, 307, 308), (sid, resp.status_code)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
@given(params=st.dictionaries(st.sampled_from(["from", "to", "names"]), _PARAM, max_size=3))
def test_rides_query_params(populated, params: dict):
    client, _ = populated
    resp = client.get("/rides", params=params, headers={"Authorization": "Bearer t"})
    assert resp.status_code < 500, (params, resp.text[:200])
