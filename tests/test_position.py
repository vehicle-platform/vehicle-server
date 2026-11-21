"""The shared position-name rule (D-076, invariant 7)."""

from __future__ import annotations

import json

import pytest

from vehicle_server.defs import DEFS_ROOT, vehicle_catalog, vehicle_derived
from vehicle_server.position import is_position_name


@pytest.mark.parametrize(
    "name",
    [
        "derived.gps_latitude",
        "sensor.gps_lon",
        "sensor.gps_altitude_m",
        "derived.height_above_ground",
        "sensor.hMSL",
        "sensor.gpsLat",
        "derived.ecef_x",
        "derived.lat_change",
    ],
)
def test_position_names_are_refused(name: str):
    assert is_position_name(name)


@pytest.mark.parametrize(
    "name", ["did.THROTTLE_POS", "sensor.throttle_pos_pct", "derived.altitude_change"]
)
def test_non_position_names_pass(name: str):
    assert not is_position_name(name)


def test_no_defs_series_name_looks_like_a_position():
    names = (
        [f"did.{name}" for name in vehicle_catalog.SIGNALS]
        + [f"sensor.{name}" for name in vehicle_derived.SENSORS]
        + [f"derived.{name}" for name in vehicle_derived.SIGNALS]
    )
    assert [name for name in names if is_position_name(name)] == []


@pytest.fixture(scope="module")
def vectors() -> dict:
    return json.loads((DEFS_ROOT / "privacy" / "position_vectors.json").read_text())


@pytest.mark.position_vectors
def test_server_rule_is_the_defs_rule():
    import vehicle_defs.position as defs_position

    assert is_position_name is defs_position.is_position_name


@pytest.mark.position_vectors
def test_defs_position_vectors(vectors: dict):
    """The defs golden vectors (privacy/position_vectors.json) pass through our import."""
    assert vectors["is_position_key"]
    for case in vectors["is_position_key"]:
        assert is_position_name(case["name"]) is case["expected"], case["name"]
    for case in vectors["drop_position_columns"]:
        kept = [c for c in case["columns"] if not is_position_name(c)]
        assert kept == case["expected"]
