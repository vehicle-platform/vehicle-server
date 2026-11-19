"""D-105 coast-down summaries on synthetic rides generated from known parameters."""

from __future__ import annotations

import math

import pytest

from vehicle_server.defs import vehicle_derived
from vehicle_server.derived import engine, summary
from vehicle_server.derived.d103_common import CLUTCH_DISENGAGED, MOVING_NEUTRAL
from vehicle_server.derived.inputs import STANDARD_GRAVITY_MPS2, constant

from .derived_helpers import FakeInputs

SPECS = vehicle_derived.SIGNALS
GRID_MS = SPECS["vehicle_accel"]["period_ms"]
MASS = constant("vehicle_wet_mass_kg") + constant("rider_mass_default_kg")
F_ROLL, CDA, RHO = 25.0, 0.45, 1.2
ACCEL_MPS2 = 1.2
TOP_MPS = 25.0
DT_MS = 10


def _grade(t_s: float) -> float:
    return 4.0 * math.sin(2 * math.pi * t_s / 30.0)  # percent


def _simulate(
    offset: float = 0.0,
    f_roll: float = F_ROLL,
    cda: float = CDA,
    end_speed: float = 5.0,
    clutch_value: float = float(CLUTCH_DISENGAGED),
) -> tuple[dict, list[engine.SignalOutput]]:
    """Accelerate to TOP_MPS (clutch engaged), then coast (clutch disengaged) to end_speed.
    dv/dt includes the grade term; the IMU reads dv/dt + g sin(grade) + offset every 10 ms."""
    v, t = 0.0, 0
    coasting = False
    times, speed, imu = [], [], []
    accel_at: dict[int, float] = {}
    phase_at: dict[int, bool] = {}
    while True:
        s = t / 1000.0
        g_term = STANDARD_GRAVITY_MPS2 * math.sin(math.atan(_grade(s) / 100.0))
        if not coasting and v >= TOP_MPS:
            coasting = True
        if coasting:
            dvdt = -(f_roll + cda * 0.5 * RHO * v * v) / MASS - g_term
        else:
            dvdt = ACCEL_MPS2
        times.append(t)
        speed.append(v * 3.6)
        imu.append(dvdt + g_term + offset)
        accel_at[t], phase_at[t] = dvdt, coasting
        if coasting and v <= end_speed:
            break
        v += dvdt * DT_MS / 1000.0
        t += DT_MS
    ticks = list(range(0, t + 1, GRID_MS))
    out = {
        "vehicle_accel": [accel_at[k - k % DT_MS] for k in ticks],
        "clutch_state": [clutch_value if phase_at[k] else 0.0 for k in ticks],
        "neutral_coasting_state": [0.0] * len(ticks),
        "air_density": [RHO] * len(ticks),
        "road_grade": [_grade(k / 1000.0) for k in ticks],
    }
    series = {
        "did.VEHICLE_SPEED": (times, speed),
        "sensor.imu_accel_x": (times, imu),
    }
    outputs = [
        engine.SignalOutput(n, SPECS[n]["unit"], ticks, vals, [None] * len(ticks))
        for n, vals in out.items()
    ]
    return series, outputs


def _run(series: dict, outputs: list[engine.SignalOutput]):
    return summary.evaluate(FakeInputs(series), engine.Evaluation(outputs=outputs))


def _result(result, name: str) -> tuple[float | None, str | None]:
    entry = result.coverage[name]
    assert entry["status"] == "computed", entry
    return entry["value"], entry["flag"]


def _replace(outputs, name: str, values) -> list[engine.SignalOutput]:
    return [
        engine.SignalOutput(o.name, o.unit, o.times, list(values), o.flags) if o.name == name else o
        for o in outputs
    ]


@pytest.mark.parametrize(
    "offset", [0.0, 0.06 * STANDARD_GRAVITY_MPS2, -0.04 * STANDARD_GRAVITY_MPS2]
)
def test_fit_recovers_the_parameters_on_a_grade_with_an_imu_offset(offset):
    series, outputs = _simulate(offset=offset)
    result = _run(series, outputs)
    cda, _ = _result(result, "coast_down_cda")
    f_roll, _ = _result(result, "coast_down_rolling_resistance")
    assert cda == pytest.approx(CDA, rel=0.02)
    assert f_roll == pytest.approx(F_ROLL, abs=1.5)


def test_other_parameters_are_recovered_too():
    series, outputs = _simulate(offset=0.3, f_roll=40.0, cda=0.6)
    result = _run(series, outputs)
    assert _result(result, "coast_down_cda")[0] == pytest.approx(0.6, rel=0.02)
    assert _result(result, "coast_down_rolling_resistance")[0] == pytest.approx(40.0, abs=1.5)


def test_neutral_state_alone_makes_a_coast():
    series, outputs = _simulate()
    clutch = [0.0] * len(outputs[0].times)  # clutch stays engaged, neutral set while coasting
    coasting = [
        float(MOVING_NEUTRAL) if c == CLUTCH_DISENGAGED else 0.0
        for c in _col(outputs, "clutch_state")
    ]
    outputs = _replace(outputs, "clutch_state", clutch)
    outputs = _replace(outputs, "neutral_coasting_state", coasting)
    assert _result(_run(series, outputs), "coast_down_cda")[0] == pytest.approx(CDA, rel=0.02)


def _col(outputs, name):
    return next(o.values for o in outputs if o.name == name)


def test_no_coast_ticks_is_insufficient_samples():
    series, outputs = _simulate()
    outputs = _replace(outputs, "clutch_state", [0.0] * len(outputs[0].times))
    for name in ("coast_down_cda", "coast_down_rolling_resistance"):
        assert _result(_run(series, outputs), name) == (None, "insufficient_samples")


def test_a_short_coast_is_insufficient_samples():
    series, outputs = _simulate(end_speed=23.8)  # 25 -> 23.8 m/s: less than the segment wait
    assert _result(_run(series, outputs), "coast_down_cda") == (None, "insufficient_samples")


def test_a_narrow_speed_spread_is_na(monkeypatch):
    series, outputs = _simulate()
    from vehicle_server.defs import vehicle_constants

    old = vehicle_constants.CONSTANTS["coast_down_min_speed_spread_kmh"]
    monkeypatch.setitem(
        vehicle_constants.CONSTANTS, "coast_down_min_speed_spread_kmh", (200.0, *old[1:])
    )
    assert _result(_run(series, outputs), "coast_down_cda") == (None, "speed_spread")


def test_no_moving_tick_with_grade_means_no_offset():
    series, outputs = _simulate()
    no_grade = [None] * len(outputs[0].times)
    result = _run(series, _replace(outputs, "road_grade", no_grade))
    assert _result(result, "coast_down_cda") == (None, "no_offset")
    no_accel = _replace(outputs, "vehicle_accel", no_grade)
    assert _result(_run(series, no_accel), "coast_down_rolling_resistance") == (None, "no_offset")


def test_an_out_of_range_fit_is_na():
    series, outputs = _simulate(cda=1.5)  # CdA above the defs range 0.1..1.0
    assert _result(_run(series, outputs), "coast_down_cda") == (None, "out_of_range")
    series, outputs = _simulate(f_roll=250.0)
    assert _result(_run(series, outputs), "coast_down_rolling_resistance") == (None, "out_of_range")


def test_a_singular_fit_is_na():
    from vehicle_server.derived import coast_down

    assert coast_down._ols([(2.0, 1.0), (2.0, 3.0), (2.0, 5.0)]) is None
    assert coast_down._ols([(1.0, 3.0), (2.0, 5.0)]) == pytest.approx((1.0, 2.0))


def _coast_rows(series, outputs):
    """The (x, y) points of the fit of one signal (the fit is spied on, both signals run it)."""
    from vehicle_server.derived import coast_down

    captured: list = []
    original = coast_down._ols

    def spy(points):
        captured.extend(points)
        return original(points)

    coast_down._ols = spy
    try:
        _run(series, outputs)
    finally:
        coast_down._ols = original
    return captured[: len(captured) // 2]


def _count_ticks(series, outputs) -> int:
    return len(_coast_rows(series, outputs))


def _expected_ticks(series, outputs, clutch) -> int:
    """Reference count: in-band coast ticks after segment_ms of unbroken coast (a tick out of
    the band or not coasting breaks the coast)."""
    speeds = dict(zip(*series["did.VEHICLE_SPEED"], strict=True))
    low, high = constant("coast_down_speed_min_kmh"), constant("coast_down_speed_max_kmh")
    wait = constant("coast_down_min_segment_ms")
    start, count = None, 0
    for t, c in zip(outputs[0].times, clutch, strict=True):
        if c == 1.0 and low <= speeds[t] <= high:
            start = t if start is None else start
            count += t - start >= wait
        else:
            start = None
    return count


def test_the_first_min_segment_ms_of_a_coast_is_left_out():
    series, outputs = _simulate()
    clutch = _col(outputs, "clutch_state")
    count = _count_ticks(series, outputs)
    assert count == _expected_ticks(series, outputs, clutch)
    wait_ticks = math.ceil(constant("coast_down_min_segment_ms") / GRID_MS)
    assert count <= sum(c == 1.0 for c in clutch) - wait_ticks


def test_a_break_restarts_the_segment_wait():
    series, outputs = _simulate()
    clutch = list(_col(outputs, "clutch_state"))
    base = _count_ticks(series, outputs)
    clutch[clutch.index(1.0) + 150] = 0.0  # one engaged tick in the middle of the coast
    broken = _count_ticks(series, _replace(outputs, "clutch_state", clutch))
    wait_ticks = math.ceil(constant("coast_down_min_segment_ms") / GRID_MS)
    assert broken == _expected_ticks(series, outputs, clutch)
    assert broken == base - 1 - wait_ticks


def test_a_stale_speed_gap_is_not_a_coast_tick_and_breaks_the_coast():
    series, outputs = _simulate()
    times, speed = series["did.VEHICLE_SPEED"]
    base = _count_ticks(series, outputs)
    keep = [i for i, t in enumerate(times) if not 30000 <= t <= 31000]  # 1 s without speed
    gapped = dict(
        series, **{"did.VEHICLE_SPEED": ([times[i] for i in keep], [speed[i] for i in keep])}
    )
    assert _count_ticks(gapped, outputs) < base - 8  # >= 8 ticks of the gap plus the re-wait


def test_a_stale_imu_gap_is_not_a_coast_tick():
    series, outputs = _simulate()
    times, imu = series["sensor.imu_accel_x"]
    base = _count_ticks(series, outputs)
    keep = [i for i, t in enumerate(times) if not 40000 <= t <= 41000]
    gapped = dict(
        series, **{"sensor.imu_accel_x": ([times[i] for i in keep], [imu[i] for i in keep])}
    )
    assert _count_ticks(gapped, outputs) < base - 8
    assert _result(_run(gapped, outputs), "coast_down_cda")[0] == pytest.approx(CDA, rel=0.02)


def test_stale_derived_inputs_are_not_coast_ticks():
    series, outputs = _simulate()
    base = _count_ticks(series, outputs)
    density = [None] * len(outputs[0].times)  # air_density invalid everywhere
    assert _count_ticks(series, _replace(outputs, "air_density", density)) == 0 < base


def test_missing_inputs_are_reported():
    series, outputs = _simulate()
    series = {k: v for k, v in series.items() if k != "sensor.imu_accel_x"}
    entry = _run(series, outputs).coverage["coast_down_cda"]
    assert entry == {"status": "missing_inputs", "missing": ["sensor.imu_accel_x"]}
