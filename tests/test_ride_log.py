"""ride_log.py: rt-core's binary ride log (D-154) to Parquet and a report."""

import json
import struct
import zlib

import pyarrow.parquet as pq
import pytest

from vehicle_server import cli
from vehicle_server import ride_log as converter
from vehicle_server.defs import ride_log as layout

RPM = 0xF40C
GEAR = layout.DERIVED_NAMES.index("gear_estimate")


def rec(rtype, stamp, fmt, *values):
    payload = struct.pack(fmt, *values)
    return struct.pack("<BBI", rtype, len(payload), stamp) + payload


def did(stamp, value=1500.0, state=1, code=RPM):
    return rec(2, stamp, "<HBf", code, state, value)


META = rec(1, 0, "6s", b"0.14.0")


def block(seq, records, *, session=3, table=layout.TABLE_ID, dropped=0, last=False):
    head = struct.pack(
        "<4sHHIIIIIB3x", b"RLG1", 32, len(records), session, seq, 0, dropped, table, int(last)
    )
    body = (head + records).ljust(4092, b"\0")
    return body + struct.pack("<I", zlib.crc32(body))


def rows(data):
    return converter.build(data)[0].to_pylist()


def test_every_kind_of_record():
    data = block(
        0,
        META
        + rec(5, 90, "<HB", 4, 1)
        + did(100)
        + rec(3, 200, "<HBBf", GEAR, 2, 0, 3.0)
        + rec(4, 300, "<HBBBf", GEAR, 1, 3, 14, 9.0),
        last=True,
    )
    table, report = converter.build(data)
    epoch, sample, derived, ride = table.to_pylist()
    assert (epoch["kind"], epoch["code"], epoch["state"], epoch["value"]) == (
        "epoch", 4, "open", None,
    )  # fmt: skip
    assert sample == {
        "log_session": 3, "time_ms": 100, "kind": "did", "code": RPM, "signal": "ENGINE_SPEED",
        "unit": "rpm", "state": "valid", "flag": None, "ride_closed": None, "value": 1500.0,
    }  # fmt: skip
    assert (derived["signal"], derived["value"], derived["flag"]) == ("gear_estimate", 3.0, "none")
    assert (ride["state"], ride["flag"], ride["ride_closed"]) == ("invalid", "no_data", True)
    assert ride["value"] is None  # an invalid value is never handed on
    assert report["firmware_version"] == "0.14.0"
    assert report["records"] == {"epoch": 1, "did": 1, "derived": 1, "ride": 1}
    assert (report["closed"], report["duration_ms"], report["unnamed_codes"]) == (True, 300, 0)


@pytest.mark.parametrize("state", [0, 2, 77])
def test_a_value_that_is_not_valid_is_null(state):
    assert rows(block(0, did(1, state=state)))[0]["value"] is None


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_value_that_is_not_finite_is_null(value):
    assert rows(block(0, did(1, value=value)))[0]["value"] is None


def test_a_log_of_other_defs_keeps_the_index_but_gets_no_name():
    data = block(0, rec(3, 1, "<HBBf", GEAR, 2, 0, 3.0) + did(2), table=1)
    table, report = converter.build(data)
    derived, sample = table.to_pylist()
    assert (derived["code"], derived["signal"], derived["value"]) == (GEAR, None, 3.0)
    assert sample["signal"] == "ENGINE_SPEED"  # a DID names itself
    assert (report["derived_names_known"], report["unnamed_codes"]) == (False, 1)


def test_an_index_or_did_outside_the_tables_has_no_name():
    data = block(0, rec(3, 1, "<HBBf", 60000, 2, 0, 3.0) + did(2, code=0x1234))
    assert [r["signal"] for r in rows(data)] == [None, None]


def test_time_goes_on_over_the_u32_wrap_and_small_steps_back():
    stamps = [2**32 - 100, 2**32 - 10, 2**32 - 20, 5, 2**32 - 1, 50]
    data = block(0, b"".join(did(s) for s in stamps))
    times = [r["time_ms"] - 2**32 for r in rows(data)]
    assert times == [-100, -10, -20, 5, -1, 50]
    assert converter.build(data)[1]["duration_ms"] == 150


def test_losses_are_reported():
    bad = bytearray(block(1, did(2)))
    bad[40] ^= 1
    data = block(0, META + did(1)) + bytes(bad) + block(4, did(3), dropped=6) + b"x" * 10
    report = converter.build(data)[1]
    assert (report["bad_blocks"], report["missing_blocks"], report["cut_bytes"]) == (1, 2, 10)
    assert (report["dropped_records"], report["closed"]) == (6, False)


@pytest.mark.parametrize(
    "data", [b"", bytes(4096), b"PK\x03\x04" * 1024], ids=["empty", "0", "zip"]
)
def test_a_file_that_is_no_log_is_refused(data):
    with pytest.raises(converter.RideLogError):
        converter.build(data)


def test_a_log_with_only_a_version_gives_an_empty_table():
    table, report = converter.build(block(0, META, last=True))
    assert (table.num_rows, table.schema, report["duration_ms"]) == (0, converter.SCHEMA, 0)


def test_cli_writes_both_files_and_does_not_overwrite(tmp_path, capsys):
    source = tmp_path / "ride_00001.rlg"
    source.write_bytes(block(0, META + did(1), last=True))
    out = tmp_path / "out"
    args = ["ride-log", "convert", str(source), "--out", str(out)]

    def run(argv):
        with pytest.raises(SystemExit) as exit_info:
            cli.main(argv)
        return exit_info.value.code

    assert run(args) == 0
    assert sorted(p.name for p in out.iterdir()) == ["ride_00001.parquet", "ride_00001.report.json"]
    assert pq.read_table(out / "ride_00001.parquet").num_rows == 1
    assert json.loads((out / "ride_00001.report.json").read_text())["log_session"] == 3
    assert run(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert run([*args, "--force"]) == 0
    assert run(["ride-log", "convert", str(tmp_path / "none.rlg"), "--out", str(out)]) == 1
