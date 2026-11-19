"""data_quality_mask (D-104): every bit, the exclusions, unknown = bad, the sum."""

from __future__ import annotations

import pytest

from tests.derived_helpers import FakeInputs, const_series, env_for, patch_const
from vehicle_server.decode import vsig_state
from vehicle_server.defs import vehicle_cl250, vehicle_constants, vehicle_derived
from vehicle_server.derived import engine
from vehicle_server.derived.d104_quality import (
    NRC_REQUEST_OUT_OF_RANGE,
    data_quality_mask,
    did_is_bad,
    unverified_dids,
)
from vehicle_server.derived.formulas import FORMULAS
from vehicle_server.derived.inputs import TesterTable

SPEC = vehicle_derived.SIGNALS["data_quality_mask"]
BIT = {name: 1 << pos for pos, name in SPEC["bits"].items()}
VALID, STALE, SKIPPED = vsig_state("valid"), vsig_state("stale"), vsig_state("skipped")
NEVER, NRC = vsig_state("neverReceived"), vsig_state("negativeResponse")
STALL_GAP = vehicle_constants.CONSTANTS["data_quality_tester_stall_gap_ms"][0]

# One DID per poll period (the first of the table), with its stale limit.
BY_PERIOD: dict[int, tuple[int, int]] = {}
for _name, _entry in vehicle_cl250.DIDS.items():
    BY_PERIOD.setdefault(_entry[8], (_entry[0], vehicle_cl250.DID_STALE_AFTER_MS[_name]))
ALL_DIDS = [
    (entry[0], vehicle_cl250.DID_STALE_AFTER_MS[n]) for n, entry in vehicle_cl250.DIDS.items()
]
T0 = 100_000


def _row(spec: tuple[int, ...]) -> tuple[int, int, int]:
    return (spec[0], spec[1], spec[2] if len(spec) > 2 else 0)


def all_good(t: int = T0, overrides: dict[int, tuple[int, ...]] | None = None) -> TesterTable:
    """Every DID valid with age 0 at t, except `overrides` {did: (state, age_ms[, raw])}."""
    overrides = overrides or {}
    rows = [(t, did, *_row(overrides.get(did, (VALID, 0)))) for did, _ in ALL_DIDS]
    return TesterTable.from_rows(rows)


def mask(table: TesterTable, t: int = T0, bus=0.0, gap=0.0) -> float:
    inputs = {
        "sensor.can_bus_off_count": ([t], [bus]),
        "sensor.tester_step_gap_max": ([t], [gap]),
    }
    env = env_for("data_quality_mask", inputs)
    env.tester = table
    value, flag = data_quality_mask(env, [t])[0]
    assert flag is None
    return value


def test_bits_come_from_the_defs_and_cover_every_poll_period():
    assert set(BY_PERIOD) == {int(n[5:-2]) for n in BIT if n.startswith("poll_")}
    assert len(set(BIT.values())) == len(BIT)


def test_all_good_is_zero():
    assert mask(all_good()) == 0


@pytest.mark.parametrize("period", sorted(BY_PERIOD))
def test_each_poll_bit_sets_on_a_stale_did_of_its_period(period):
    did, limit = BY_PERIOD[period]
    table = all_good(overrides={did: (VALID, limit + 1)})
    assert mask(table) == BIT[f"poll_{period}ms"]


def test_age_at_the_limit_is_not_stale_and_ageing_to_sample_time_counts():
    did, limit = BY_PERIOD[110]
    assert mask(all_good(overrides={did: (VALID, limit)})) == 0
    # a record stored 1 ms ago with age == limit is over the limit now
    assert mask(all_good(t=T0 - 1, overrides={did: (STALE, limit)}), t=T0) == BIT["poll_110ms"]


def test_never_received_and_missing_record_and_nrc_count():
    did, _ = BY_PERIOD[200]
    assert mask(all_good(overrides={did: (NEVER, 65535)})) == BIT["poll_200ms"]
    assert mask(all_good(overrides={did: (NRC, 0)})) == BIT["poll_200ms"]
    rows = [(T0, d, VALID, 0, 0) for d, _ in ALL_DIDS if d != did]  # no record at all
    assert mask(TesterTable.from_rows(rows)) == BIT["poll_200ms"]


def test_skipped_does_not_count():
    did, _ = BY_PERIOD[800]
    assert mask(all_good(overrides={did: (SKIPPED, 65535)})) == 0
    assert not did_is_bad(all_good(overrides={did: (SKIPPED, 0)}), did, 1, T0)


def test_record_after_the_sample_time_is_not_seen():
    did, _ = BY_PERIOD[110]
    rows = [(T0, d, VALID, 0, 0) for d, _ in ALL_DIDS if d != did] + [(T0 + 50, did, VALID, 0, 0)]
    assert mask(TesterTable.from_rows(rows)) == BIT["poll_110ms"]


def test_bus_off_compares_with_the_previous_sample_and_starts_at_zero():
    table = all_good(t=0)
    grid = [T0, T0 + 110, T0 + 220, T0 + 330]
    counts = [0.0, 0.0, 1.0, 1.0]
    inputs = {
        "sensor.can_bus_off_count": (grid, counts),
        "sensor.tester_step_gap_max": (grid, [0.0] * 4),
    }
    env = env_for("data_quality_mask", inputs)
    env.tester = table
    # all DIDs are stale at T0 (record at t=0, age grows); isolate the bus_off bit
    bits = [int(v) & BIT["bus_off"] for v, _ in data_quality_mask(env, grid)]
    assert bits == [0, 0, BIT["bus_off"], 0]
    # first sample with a non-zero counter: greater than 0 before the first
    env2 = env_for(
        "data_quality_mask",
        {
            "sensor.can_bus_off_count": ([T0], [3.0]),
            "sensor.tester_step_gap_max": ([T0], [0.0]),
        },
    )
    env2.tester = table
    assert int(data_quality_mask(env2, [T0])[0][0]) & BIT["bus_off"]


def test_tester_stall_threshold_is_the_constant_and_strict():
    assert mask(all_good(), gap=STALL_GAP) == 0
    assert mask(all_good(), gap=STALL_GAP + 1) == BIT["tester_stall"]


def test_stall_threshold_follows_the_constant(monkeypatch):
    patch_const(monkeypatch, "data_quality_tester_stall_gap_ms", 50.0)
    assert mask(all_good(), gap=51.0) == BIT["tester_stall"]
    assert mask(all_good(), gap=50.0) == 0


def test_stale_or_missing_health_input_sets_its_bit():
    table = all_good()
    env = env_for(
        "data_quality_mask",
        {
            "sensor.can_bus_off_count": ([T0 - 10_000], [0.0]),  # far older than its limit
            "sensor.tester_step_gap_max": ([T0 - 10_000], [0.0]),
        },
    )
    env.tester = table
    value, flag = data_quality_mask(env, [T0])[0]
    assert flag is None and int(value) == BIT["bus_off"] | BIT["tester_stall"]


def test_value_is_the_sum_of_the_set_bits():
    d110, l110 = BY_PERIOD[110]
    d2000, _ = BY_PERIOD[2000]
    table = all_good(overrides={d110: (VALID, l110 + 5), d2000: (NRC, 0)})
    expected = BIT["poll_110ms"] | BIT["poll_2000ms"] | BIT["bus_off"] | BIT["tester_stall"]
    assert mask(table, bus=2.0, gap=STALL_GAP + 1) == expected
    assert expected <= SPEC["range"][1]


def test_engine_computes_it_with_a_tester_table_and_without_one():
    grid = (T0, T0 + 440, 110)
    sensors = {
        "sensor.can_bus_off_count": const_series(*grid, 0.0),
        "sensor.tester_step_gap_max": const_series(*grid, 0.0),
    }

    class WithTable(FakeInputs):
        def tester_table(self):
            return all_good(T0)

    result = engine.evaluate(
        WithTable(sensors), formulas={"data_quality_mask": FORMULAS["data_quality_mask"]}
    )
    entry = result.coverage["data_quality_mask"]
    assert entry["status"] == engine.COMPUTED and entry["valid_rows"] == entry["rows"] == 5
    out = result.outputs[0]
    # stale DIDs show up as bits, the signal itself stays valid (a stale DID does not invalidate it)
    assert out.values[0] == 0.0 and out.values[-1] > 0 and None not in out.values

    bare = engine.evaluate(FakeInputs(sensors))
    assert bare.coverage["data_quality_mask"]["missing"] == ["tester_table"]


def test_session_inputs_builds_the_tester_table_from_signals_parquet(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from vehicle_server.derived.inputs import SessionInputs

    (tmp_path / "parquet").mkdir()
    did, _ = BY_PERIOD[110]
    rows = {
        "device_time_ms": [1000, 1200, 1400, None],
        "did": [did, did, did, did],
        "state": [VALID, NRC, SKIPPED, VALID],
        "age_ms": [10, 0, 65535, 0],
        "raw": [5, 0x31, 0, 0],
    }
    pq.write_table(pa.table(rows), tmp_path / "parquet" / "signals.parquet")
    inputs = SessionInputs(tmp_path)
    table = inputs.tester_table()
    assert table.at(did, 999) is None
    assert (table.at(did, 1050).state, table.at(did, 1050).age_ms) == (VALID, 60)
    assert table.at(did, 1300).state == NRC
    assert table.at(did, 1500).state == SKIPPED
    assert SessionInputs(tmp_path / "nowhere").tester_table() is None


UNVERIFIED = sorted(unverified_dids())
VERIFIED = [did for did, _ in ALL_DIDS if did not in unverified_dids()]
OUT_OF_RANGE = NRC_REQUEST_OUT_OF_RANGE


def test_verified_flags_match_the_defs_table():
    assert len(VERIFIED) == 5 and len(UNVERIFIED) == len(ALL_DIDS) - 5
    assert vehicle_cl250.DIDS["ENGINE_SPEED"][0] in VERIFIED


def stopped_table(did: int, *, answered_before: bool, nrc: int = OUT_OF_RANGE) -> TesterTable:
    rows = [(T0, d, VALID, 0, 0) for d, _ in ALL_DIDS if d != did]
    if answered_before:
        rows.append((T0 - 5000, did, VALID, 0, 7))
    rows.append((T0, did, NRC, 0, nrc))
    return TesterTable.from_rows(rows)


def test_unverified_did_with_nrc_31_and_no_positive_answer_is_stopped():
    did = UNVERIFIED[0]
    table = stopped_table(did, answered_before=False)
    assert not did_is_bad(table, did, 6000, T0)
    assert mask(table) == 0  # no poll bit for a stopped DID


def test_unverified_did_that_answered_before_still_counts():
    did = UNVERIFIED[0]
    assert did_is_bad(stopped_table(did, answered_before=True), did, 6000, T0)


def test_verified_did_with_nrc_31_still_counts():
    did = VERIFIED[0]
    assert did_is_bad(stopped_table(did, answered_before=False), did, 6000, T0)


def test_unverified_did_with_another_nrc_still_counts():
    did = UNVERIFIED[0]
    assert did_is_bad(stopped_table(did, answered_before=False, nrc=0x22), did, 6000, T0)
