"""The node restarts during a recording: its counters and uptime start again near zero.

The gap between the last value before and the first one after says nothing about lost data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from vehicle_server.report import _recorded_ms, build_report

from .conftest import copy_fixture

UPTIME_MS = 60_000  # added to the recorded rows, so the second boot steps back by a minute


def _hex(raw_hex: str, seq: int, time_ms: int) -> str:
    """version (u8), seq (u8), device time (u32 little endian), then the rest unchanged."""
    raw = bytes.fromhex(raw_hex)
    return (raw[:1] + bytes([seq % 256]) + time_ms.to_bytes(4, "little") + raw[6:]).hex()


def _second_boot(path: Path, counter: str) -> tuple[int, int]:
    """Rewrites `path` as two boots with the same rows and no loss; (rows, device time covered)."""
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    step = 100
    out: list[dict[str, Any]] = []
    for boot, (first, start_ms) in enumerate(((40, UPTIME_MS), (0, 500))):
        for i, row in enumerate(rows):
            new = dict(row)
            new[counter] = str(first + i)
            new["device_time_ms"] = str(start_ms + i * step)
            new["rx_mono_ms"] = str((boot * len(rows) + i) * step + boot * 5000)
            if "raw_hex" in new:
                new["raw_hex"] = _hex(row["raw_hex"], first + i, start_ms + i * step)
            out.append(new)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, header)
        writer.writeheader()
        writer.writerows(out)
    return len(out), 2 * (len(rows) - 1) * step


def _report(session: Path) -> dict[str, Any]:
    meta = json.loads((session / "meta.json").read_text())
    summary = json.loads((session / "summary.json").read_text())
    return build_report(session, session.name, meta, summary)


def test_restart_is_not_counted_as_lost_imu_samples(fixtures_dir: Path, tmp_path: Path) -> None:
    session = copy_fixture(fixtures_dir / "v3_session", tmp_path / "s")
    count, covered_ms = _second_boot(session / "imu.csv", "sample_index")
    imu = _report(session)["imu"]
    assert imu["sample_count"] == count
    assert imu["missing_samples"] == 0 and imu["loss_percent"] == 0.0
    assert imu["effective_rate_hz"] == count / (covered_ms / 1000.0)


def test_restart_is_not_counted_as_lost_packets_or_blocks(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    session = copy_fixture(fixtures_dir / "v4_gps_session", tmp_path / "s")
    _second_boot(session / "telemetry.csv", "seq")
    count, covered_ms = _second_boot(session / "gps.csv", "seq")
    report = _report(session)
    assert len(report["ordering"]["device_time_ms_resets"]) == 1  # still reported
    assert report["loss"]["lost_count"] == 0
    assert report["gps"]["lost_or_skipped_blocks"] == 0
    assert report["gps"]["effective_rate_hz"] == (count - 1) / (covered_ms / 1000.0)


def test_recorded_time_over_boots_and_the_uint32_wrap() -> None:
    assert _recorded_ms([]) == 0
    assert _recorded_ms([5000, 5010, 5005, 6000]) == 1000  # a small overlap is no restart
    assert _recorded_ms([50_000, 60_000, 100, 2100]) == 12_000
    assert _recorded_ms([2**32 - 1000, 500]) == 1500
