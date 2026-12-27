"""A node reset (or a uint32 wrap) in the middle of a ride keeps one time axis."""

from __future__ import annotations

import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tests.make_demo_session import write_session
from vehicle_server import series
from vehicle_server.config import Settings
from vehicle_server.derived.device_clock import UINT32, DeviceClock
from vehicle_server.derived.inputs import SessionInputs
from vehicle_server.ingest import ingest_path


def test_a_reset_moves_the_later_rows_forward_by_the_phone_clock() -> None:
    clock = DeviceClock.from_rows([0, 100, 4100, 4200], [50_000, 50_100, 1500, 1600])
    assert clock.resets == 1
    assert clock.axis([100, 4100, 4200], [50_100, 1500, 1600]) == [50_100, 54_100, 54_200]


def test_several_resets_and_a_wrap_add_up() -> None:
    top = UINT32 - 50
    clock = DeviceClock.from_rows([0, 100, 9100, 30_000, 31_000], [top, 50, 9050, 2000, 3000])
    assert clock.resets == 1
    axis = clock.axis([0, 100, 9100, 30_000], [top, 50, 9050, 2000])
    assert axis == [top, UINT32 + 50, UINT32 + 9050, UINT32 + 29_950]


def test_rows_of_another_table_that_cross_the_reset_go_to_their_own_side() -> None:
    clock = DeviceClock.from_rows([0, 1000, 4000, 5000], [60_000, 61_000, 1500, 2500])
    # the first is delivered late (sent before the reset), the second before the reference row
    assert clock.axis([4050, 3950], [61_050, 1450]) == [61_050, 63_950]


def test_a_delivery_stall_is_not_a_reset() -> None:
    clock = DeviceClock.from_rows([0, 100, 20_000, 20_001], [1000, 1100, 1200, 1300])
    assert clock.resets == 0


def _summaries(session: Path, data_dir: Path) -> tuple[dict, dict]:
    settings = Settings(data_dir=data_dir, api_token="x", max_upload_mb=100)
    result = ingest_path(session, settings)
    loaded = series.load_all(settings.sessions_dir / result.session_id)
    return result.report["derived_summary"], {n: (s.times, s.values) for n, s in loaded.items()}


def test_a_ride_with_a_node_reset_gives_the_same_results(tmp_path: Path) -> None:
    plain = _summaries(write_session(tmp_path / "a", scenario="highway"), tmp_path / "data-a")

    session = write_session(tmp_path / "b", scenario="highway")
    path = session / "signals.csv"
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    column = rows[0].index("device_time_ms")
    half = int(rows[-1][column]) // 2
    for row in rows[1:]:
        t = int(row[column])
        if t >= half:
            row[column] = str(t - half + 1500)
    with path.open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)

    assert _summaries(session, tmp_path / "data-b") == plain


def test_a_row_without_a_device_time_is_not_a_wrap(tmp_path: Path) -> None:
    (tmp_path / "parquet").mkdir()
    late = 3_000_000_000  # an uptime above 2**31 ms
    pq.write_table(
        pa.table(
            {
                "rx_mono_ms": [0, 100, 200],
                "device_time_ms": [late, None, late + 200],
                "engine_speed_rpm": [1500.0, None, 1600.0],
                "engine_speed_age_ms": [0, None, 0],
                "engine_speed_valid": [True, None, True],
            }
        ),
        tmp_path / "parquet" / "telemetry.parquet",
    )
    found = SessionInputs(tmp_path).series("did.ENGINE_SPEED")
    assert found is not None and found.times == [late, late + 200]
