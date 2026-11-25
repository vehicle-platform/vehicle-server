"""The synthetic demo session generator: deterministic output and every D-079 summary."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.config import Settings
from vehicle_server.defs import vehicle_derived
from vehicle_server.derived.health_windows import CLOSE_ENGINE_ZERO, CLOSE_UNKNOWN
from vehicle_server.ingest import SESSION_ID_RE, ingest_path
from vehicle_server.position import is_position_name
from vehicle_server.ride_summary import load_ride_summary

from .make_demo_session import DEFAULT_DATE, _session_id, build, main

SESSION_ID = "20260101-090000-5e55"
RAW_FILES = ("telemetry.csv", "signals.csv", "events.csv")


def _entries(report: dict) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for record in report["derived_summary"]["records"].values():
        entries.update(record["signals"])
    return entries


def _tree(path: Path) -> dict[str, bytes]:
    return {item.name: item.read_bytes() for item in sorted(path.iterdir()) if item.is_file()}


def test_demo_session_closes_every_window_and_is_deterministic(tmp_path: Path):
    session = build(tmp_path / "one")
    assert session.name == "synthetic-demo-20260101"

    again = build(tmp_path / "two")
    assert _tree(session) == _tree(again)

    zipped = build(tmp_path / "zip-one", as_zip=True)
    zipped_again = build(tmp_path / "zip-two", as_zip=True)
    assert zipped.name == "synthetic-demo-20260101.zip"
    assert zipped.read_bytes() == zipped_again.read_bytes()

    settings = Settings(data_dir=tmp_path / "data", api_token="test-token", max_upload_mb=100)
    result = ingest_path(session, settings)
    report = result.report

    assert report["status"] == "ok"
    assert "error" not in report["derived"]
    assert "error" not in report["derived_summary"]

    entries = _entries(report)
    for key, spec in vehicle_derived.WINDOWS.items():
        computed = [
            entries[name].get("value")
            for name in spec["signals"]
            if entries.get(name, {}).get("status") == "computed"
        ]
        assert any(value is not None for value in computed), key

    windows = report["derived_summary"]["health_windows"]["windows"]
    assert list(windows) == list(vehicle_derived.WINDOWS)
    for key, window in windows.items():
        assert window["instances"], key
        assert any(instance["qualifies"] for instance in window["instances"]), key

    reasons = {
        instance["close_reason"] for window in windows.values() for instance in window["instances"]
    }
    assert {CLOSE_ENGINE_ZERO, CLOSE_UNKNOWN} <= reasons

    summary = load_ride_summary(settings.sessions_dir / SESSION_ID, SESSION_ID)
    by_name = {entry["name"]: entry for entry in summary["signals"]}
    per_gear = by_name["ride_final_drive_ratio"]
    assert sum(gear["value"] is not None for gear in per_gear["gears"]) >= 3
    assert by_name["ride_stop_count"]["value"] >= 2

    raw = settings.sessions_dir / SESSION_ID / "raw"
    assert not (raw / "gps.csv").exists()
    for name in RAW_FILES:
        with (raw / name).open(newline="") as handle:
            header = next(csv.reader(handle))
        assert not any(is_position_name(column) for column in header), name
    parquet_dir = settings.sessions_dir / SESSION_ID / "parquet"
    assert not (parquet_dir / "gps.parquet").exists()
    for path in sorted(parquet_dir.glob("*.parquet")):
        names = pq.read_schema(path).names
        assert not any(is_position_name(column) for column in names), path.name

    assert zipped.is_file()


# --- scenarios (D-127 item 4) ---------------------------------------------------------------

SCENARIOS = ("baseline", "highway", "city-hot", "weak-charging", "cold-start")
TOKEN = {"Authorization": "Bearer test-token"}


def _scenario_id(scenario: str) -> str:
    return _session_id(DEFAULT_DATE, scenario)


@pytest.fixture(scope="module")
def ingested(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    """Every scenario through the normal import path into one data dir."""
    root = tmp_path_factory.mktemp("scenarios")
    settings = Settings(data_dir=root / "data", api_token="test-token", max_upload_mb=100)
    client = TestClient(create_app(settings))
    out: dict[str, dict] = {}
    for scenario in SCENARIOS:
        session = build(root / "in", scenario=scenario)
        report = ingest_path(session, settings).report
        session_id = _scenario_id(scenario)
        summary = load_ride_summary(settings.sessions_dir / session_id, session_id)
        scalars = {
            entry["name"]: entry["value"]
            for entry in summary["signals"]
            if entry.get("kind") == "scalar" and isinstance(entry.get("value"), (int, float))
        }
        stats = client.get(
            f"/sessions/{session_id}/stats",
            headers=TOKEN,
            params={"signals": "did.COOLANT_TEMP,did.BATTERY_VOLTAGE,did.VEHICLE_SPEED"},
        ).json()["series"]
        out[scenario] = {
            "name": session.name,
            "report": report,
            "scalars": scalars,
            "stats": {entry["name"]: entry for entry in stats},
            "dir": settings.sessions_dir / session_id,
        }
    return out


def test_scenario_names_and_ids_are_synthetic_and_distinct(ingested: dict[str, dict]) -> None:
    assert ingested["baseline"]["name"] == "synthetic-demo-20260101"
    assert _scenario_id("baseline") == SESSION_ID
    ids = {_scenario_id(scenario) for scenario in SCENARIOS}
    assert len(ids) == len(SCENARIOS)
    for scenario in SCENARIOS[1:]:
        assert ingested[scenario]["name"] == f"synthetic-{scenario}-20260101"
        assert SESSION_ID_RE.match(_scenario_id(scenario))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_ingests_cleanly_without_position(
    ingested: dict[str, dict], scenario: str
) -> None:
    report = ingested[scenario]["report"]
    assert report["status"] == "ok"
    assert "error" not in report["derived"]
    assert "error" not in report["derived_summary"]
    assert ingested[scenario]["scalars"]["ride_time"] > 0
    raw = ingested[scenario]["dir"] / "raw"
    assert not (raw / "gps.csv").exists()
    for name in RAW_FILES:
        with (raw / name).open(newline="") as handle:
            header = next(csv.reader(handle))
        assert not any(is_position_name(column) for column in header), name
    meta = json.loads((raw / "meta.json").read_text())
    assert meta["synthetic"] is True and meta["session_id"] == _scenario_id(scenario)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenarios_are_deterministic_per_date(tmp_path: Path, scenario: str) -> None:
    first = build(tmp_path / "one", True, scenario=scenario)
    again = build(tmp_path / "two", True, scenario=scenario)
    assert first.read_bytes() == again.read_bytes()
    other_day = build(tmp_path / "three", True, date(2026, 2, 3), scenario)
    assert other_day.name == first.name.replace("20260101", "20260203")
    assert other_day.read_bytes() != first.read_bytes()


def test_unknown_scenario_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        build(tmp_path, scenario="nope")


def test_cli_accepts_a_scenario(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--out", str(tmp_path), "--scenario", "city-hot", "--zip"]) == 0
    assert capsys.readouterr().out.strip().endswith("synthetic-city-hot-20260101.zip")
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path), "--scenario", "nope"])


def test_highway_is_longer_and_faster(ingested: dict[str, dict]) -> None:
    base, highway = ingested["baseline"], ingested["highway"]
    assert highway["scalars"]["ride_time"] > 1.5 * base["scalars"]["ride_time"]
    assert highway["scalars"]["ride_distance"] > 3 * base["scalars"]["ride_distance"]
    speed, base_speed = (s["stats"]["did.VEHICLE_SPEED"] for s in (highway, base))
    assert speed["max"] > 100 > base_speed["max"] and speed["mean"] > 2 * base_speed["mean"]
    assert highway["scalars"]["ride_stop_count"] < base["scalars"]["ride_stop_count"]


def test_city_hot_has_many_stops_long_idles_and_a_high_coolant(
    ingested: dict[str, dict],
) -> None:
    base, city = ingested["baseline"], ingested["city-hot"]
    assert city["scalars"]["ride_stop_count"] >= 3 * base["scalars"]["ride_stop_count"]
    assert city["scalars"]["ride_idle_time"] > 5 * base["scalars"]["ride_idle_time"]
    coolant, base_coolant = (s["stats"]["did.COOLANT_TEMP"] for s in (city, base))
    assert coolant["max"] >= 110 and coolant["max"] > base_coolant["max"] + 20


def test_weak_charging_sags_while_healthy_rides_charge(ingested: dict[str, dict]) -> None:
    weak = ingested["weak-charging"]["stats"]["did.BATTERY_VOLTAGE"]
    base = ingested["baseline"]["stats"]["did.BATTERY_VOLTAGE"]
    healthy = ingested["highway"]["stats"]["did.BATTERY_VOLTAGE"]
    assert weak["min"] < base["min"] - 0.5  # sags below the rest level (CHG-001 direction)
    assert weak["max"] <= base["max"]  # never rises with rpm (CHG-002 direction)
    assert weak["mean"] < base["mean"] < healthy["mean"]
    assert healthy["max"] >= 14.0


def test_cold_start_warms_up_slowly_from_a_low_start(ingested: dict[str, dict]) -> None:
    base, cold = ingested["baseline"]["scalars"], ingested["cold-start"]["scalars"]
    assert cold["ride_start_coolant_temp"] < 5 < base["ride_start_coolant_temp"]
    assert cold["ride_warmup_time"] > 5 * base["ride_warmup_time"]
