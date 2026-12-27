"""D-103 class-B ride summaries (LR15-4) against known answers on synthetic rides."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from vehicle_server.defs import vehicle_derived
from vehicle_server.derived import d103_summaries, engine, summary
from vehicle_server.gps_fix import fix_values_by_name

from .derived_helpers import FakeInputs, const_series, patch_const, ramp

SPECS = vehicle_derived.SIGNALS
FIX3D = fix_values_by_name()["fix3d"]
FIX2D = fix_values_by_name()["fix2d"]


def _out(name: str, times: list[int], values: list[float | None]) -> engine.SignalOutput:
    return engine.SignalOutput(name, SPECS[name]["unit"], times, values, [None] * len(times))


def _run(series: dict | None = None, outputs: list[engine.SignalOutput] | None = None):
    evaluation = engine.Evaluation(outputs=outputs or [])
    return summary.evaluate(FakeInputs(series or {}), evaluation)


def _value(result, name: str) -> tuple[float | None, str | None]:
    entry = result.coverage[name]
    assert entry["status"] == "computed", entry
    return entry["value"], entry["flag"]


# --- usage of the class-A flags and events ----------------------------------------------------


def test_flag_times_count_the_seconds_the_flag_is_set_and_never_over_a_gap():
    rows = _out("over_rev", [0, 110, 220, 330], [0.0, 1.0, 1.0, 0.0])
    assert _value(_run(outputs=[rows]), "ride_over_rev_time") == (pytest.approx(0.22), None)
    gap = _out("over_rev", [0, 110, 1000], [1.0, 1.0, 1.0])  # 330 ms stale limit caps the gap
    assert _value(_run(outputs=[gap]), "ride_over_rev_time") == (pytest.approx(0.44), None)
    cold = _out("cold_engine_abuse", [0, 110, 220], [0.0, 0.0, 0.0])
    assert _value(_run(outputs=[cold]), "ride_cold_abuse_time") == (0.0, None)
    none = _out("over_rev", [0, 110], [None, None])
    assert _value(_run(outputs=[none]), "ride_over_rev_time") == (None, "invalid_input")


def test_max_first_and_last_of_the_class_a_outputs():
    soak = _out("heat_soak_delta", [0, 110, 220], [5.0, 18.0, None])
    idle_std = _out("idle_rpm_std", [0, 110], [12.0, 30.0])
    drift = _out("idle_rpm_drift", [0, 110, 220], [4.0, 9.0, None])
    dip = _out("cranking_dip", [1000, 5000], [9.5, 8.0])
    rest = _out("battery_rest_voltage", [900, 4900], [12.6, 12.0])
    result = _run(outputs=[soak, idle_std, drift, dip, rest])
    assert _value(result, "ride_heat_soak_max")[0] == 18.0
    assert _value(result, "ride_idle_rpm_std")[0] == 30.0
    assert _value(result, "ride_idle_rpm_drift")[0] == 9.0
    assert _value(result, "ride_cranking_dip")[0] == 9.5
    assert _value(result, "ride_rest_voltage")[0] == 12.6
    empty = _run(outputs=[_out("cranking_dip", [], [])])
    assert _value(empty, "ride_cranking_dip") == (None, "invalid_input")


def test_shift_and_launch_counts():
    shifts = _out("shift_event", [1000, 2000, 3000], [400.0, 300.0, None])
    launches = _out("launch_event", [], [])
    result = _run(outputs=[shifts, launches])
    assert _value(result, "ride_shift_count")[0] == 2.0
    assert _value(result, "ride_launch_count")[0] == 0.0


# --- thermal ----------------------------------------------------------------------------------


def _thermal(coolant: list[float]) -> dict:
    times = list(range(0, 1000 * len(coolant), 1000))
    return {
        "did.COOLANT_TEMP": (times, coolant),
        "did.ENGINE_SPEED": (times, [0.0] + [900.0] * (len(times) - 1)),  # starts at 1000 ms
    }


def test_warmup_time_runs_from_the_first_rpm_to_the_first_warm_coolant_sample(monkeypatch):
    series = _thermal([20.0, 50.0, 85.0, 90.0])
    assert _value(_run(series), "ride_warmup_time") == (1.0, None)  # 2000 ms - 1000 ms
    patch_const(monkeypatch, "derived_operating_coolant_degc", 88.0)
    assert _value(_run(series), "ride_warmup_time") == (2.0, None)
    patch_const(monkeypatch, "derived_operating_coolant_degc", 95.0)
    assert _value(_run(series), "ride_warmup_time") == (None, "never_warm")


def test_warmup_time_is_invalid_when_the_ride_starts_warm():
    assert _value(_run(_thermal([85.0, 90.0])), "ride_warmup_time") == (None, "starts_warm")


def test_thermal_cycles_need_cold_then_hot_with_hysteresis(monkeypatch):
    cycles = _thermal([30.0, 60.0, 85.0, 70.0, 45.0, 90.0])
    assert _value(_run(cycles), "ride_thermal_cycle_count")[0] == 2.0
    assert _value(_run(_thermal([85.0, 90.0, 60.0, 85.0])), "ride_thermal_cycle_count")[0] == 0.0
    series = _thermal([60.0, 85.0, 45.0, 85.0])
    assert _value(_run(series), "ride_thermal_cycle_count")[0] == 1.0  # only the ride from cold
    patch_const(monkeypatch, "derived_cold_coolant_degc", 70.0)
    assert _value(_run(series), "ride_thermal_cycle_count")[0] == 2.0


def _fan(drop: float = 0.3, coolant: float = 95.0, speed: float = 0.0, rpm: float = 1400.0):
    times = list(range(0, 8001, 800))
    voltage = [14.1 if t < 4000 else 14.1 - drop for t in times]
    return {
        "did.BATTERY_VOLTAGE": (times, voltage),
        "did.COOLANT_TEMP": (times, [coolant] * len(times)),
        "did.VEHICLE_SPEED": (times, [speed] * len(times)),
        "did.ENGINE_SPEED": (times, [rpm] * len(times)),
    }


def test_fan_on_temperature_is_the_coolant_at_the_voltage_step_at_rest_idle(monkeypatch):
    assert _value(_run(_fan()), "ride_fan_on_temperature") == (95.0, None)
    for series in (_fan(drop=0.1), _fan(coolant=85.0), _fan(speed=20.0), _fan(rpm=3000.0)):
        assert _value(_run(series), "ride_fan_on_temperature") == (None, "no_fan_step")
    patch_const(monkeypatch, "ride_fan_on_temperature_voltage_step_v", 0.5)
    assert _value(_run(_fan()), "ride_fan_on_temperature") == (None, "no_fan_step")
    patch_const(monkeypatch, "ride_fan_on_temperature_voltage_step_v", 0.15)
    patch_const(monkeypatch, "ride_fan_on_temperature_coolant_min_degc", 99.0)
    assert _value(_run(_fan()), "ride_fan_on_temperature") == (None, "no_fan_step")
    patch_const(monkeypatch, "ride_fan_on_temperature_coolant_min_degc", 90.0)
    patch_const(monkeypatch, "derived_idle_rpm_max", 1300.0)
    assert _value(_run(_fan()), "ride_fan_on_temperature") == (None, "no_fan_step")


# --- throttle-torque lag ----------------------------------------------------------------------


def _lag_series(delays: list[int], step_times: list[int]) -> dict:
    """Throttle steps 10 -> 60 % at the step times (20 ms samples); the torque follows each by
    its own delay."""
    end = max(step_times) + 3000

    def throttle(t: int) -> float:
        high = any(s <= t < s + 1500 for s in step_times)
        return 60.0 if high else 10.0

    def torque(t: int) -> float:
        high = any(s + d <= t < s + d + 1500 for s, d in zip(step_times, delays, strict=True))
        return 70.0 if high else 20.0

    return {
        "did.THROTTLE_POS": ramp(0, end, 20, throttle),
        "did.ACTUAL_TORQUE_PCT": ramp(0, end, 20, torque),
    }


def _patch_poll(monkeypatch, name: str, period_ms: int) -> None:
    from vehicle_server.defs import vehicle_cl250

    old = vehicle_cl250.DIDS[name]
    monkeypatch.setitem(vehicle_cl250.DIDS, name, (*old[:8], period_ms, *old[9:]))


@pytest.fixture
def fast_poll(monkeypatch):
    """The lag machinery needs a resolvable poll; the CL250 defs poll is too slow (D-106)."""
    _patch_poll(monkeypatch, "THROTTLE_POS", 20)
    _patch_poll(monkeypatch, "ACTUAL_TORQUE_PCT", 20)


def test_throttle_torque_lag_is_na_when_the_poll_is_too_slow(monkeypatch):
    series = _lag_series([200], [1000])
    # The pinned CL250 defs: ACTUAL_TORQUE_PCT every 2000 ms > 1000 / 4.
    assert _value(_run(series), "throttle_torque_lag") == (None, "poll_too_slow")
    _patch_poll(monkeypatch, "THROTTLE_POS", 20)
    _patch_poll(monkeypatch, "ACTUAL_TORQUE_PCT", 250)  # exactly search_max / min_samples
    assert _value(_run(series), "throttle_torque_lag") == (200.0, None)
    _patch_poll(monkeypatch, "ACTUAL_TORQUE_PCT", 251)
    assert _value(_run(series), "throttle_torque_lag") == (None, "poll_too_slow")
    _patch_poll(monkeypatch, "ACTUAL_TORQUE_PCT", 20)
    _patch_poll(monkeypatch, "THROTTLE_POS", 251)  # the throttle poll counts too
    assert _value(_run(series), "throttle_torque_lag") == (None, "poll_too_slow")


def test_throttle_torque_lag_resolvability_follows_the_constants(monkeypatch, fast_poll):
    series = _lag_series([200], [1000])
    patch_const(monkeypatch, "throttle_torque_lag_min_samples", 100)  # 1000 / 100 = 10 < 20
    assert _value(_run(series), "throttle_torque_lag") == (None, "poll_too_slow")
    patch_const(monkeypatch, "throttle_torque_lag_min_samples", 4)
    patch_const(monkeypatch, "throttle_torque_lag_search_max_ms", 60)  # 60 / 4 = 15 < 20
    assert _value(_run(series), "throttle_torque_lag") == (None, "poll_too_slow")


def test_throttle_torque_lag_is_the_median_over_the_steps(monkeypatch, fast_poll):
    assert _value(_run(_lag_series([200], [1000])), "throttle_torque_lag") == (200.0, None)
    series = _lag_series([100, 300, 200], [1000, 6000, 11000])
    assert _value(_run(series), "throttle_torque_lag") == (200.0, None)
    even = _lag_series([100, 300], [1000, 6000])
    assert _value(_run(even), "throttle_torque_lag") == (200.0, None)
    patch_const(
        monkeypatch, "throttle_torque_lag_step_min_pct", 60.0
    )  # the 50 % steps are too small
    assert _value(_run(series), "throttle_torque_lag") == (None, "no_step")


def test_throttle_torque_lag_without_a_step_is_invalid_and_a_slow_rise_is_no_step(
    monkeypatch, fast_poll
):
    flat = _lag_series([200], [1000])
    flat["did.THROTTLE_POS"] = const_series(0, 4000, 20, 30.0)
    assert _value(_run(flat), "throttle_torque_lag") == (None, "no_step")
    series = _lag_series([200], [1000])
    patch_const(monkeypatch, "throttle_torque_lag_step_window_ms", 0)  # the rise takes one sample
    assert _value(_run(series), "throttle_torque_lag") == (None, "no_step")


# --- steady speed: final drive, speedometer, tyre radius --------------------------------------

PRIMARY = 2.807
SECONDARY = 2.642
GEAR4 = 1.35


def _steady(
    ecu: float = 100.0,
    gnss_mps: float = 26.0,
    fix: float = FIX3D,
    accuracy: float = 0.1,
    end: int = 20000,
    jitter: float = 0.0,
    radius: float = 0.3,
) -> dict:
    # the engine speed that gives `radius` for 26 m/s in 4th gear
    rpm = gnss_mps / radius * 60.0 / math.tau * PRIMARY * GEAR4 * SECONDARY
    return {
        "did.VEHICLE_SPEED": ramp(
            0, end, 100, lambda t: ecu + (jitter if t // 100 % 2 else -jitter)
        ),
        "did.ENGINE_SPEED": const_series(0, end, 100, rpm),
        "sensor.gps_ground_speed": const_series(0, end, 100, gnss_mps),
        "sensor.gps_speed_accuracy": const_series(0, end, 100, accuracy),
        "sensor.gps_fix_type": const_series(0, end, 100, fix),
    }


def _gear_rows(end: int = 20000, gear: float = 4.0, ratio: float = GEAR4) -> list:
    times = list(range(0, end + 1, 110))
    return [
        _out("gear_estimate", times, [gear] * len(times)),
        _out("gearbox_ratio_measured", times, [ratio] * len(times)),
    ]


def test_speedometer_error_and_tyre_radius_at_steady_speed():
    result = _run(_steady(), _gear_rows())
    error, flag = _value(result, "speedometer_error")
    assert flag is None and error == pytest.approx((100.0 - 93.6) / 93.6 * 100.0)
    radius = _value(result, "effective_tyre_radius")[0]
    assert radius == pytest.approx(0.3)  # GNSS speed over the wheel speed from the engine side


def test_tyre_radius_is_the_median_and_needs_a_valid_gear():
    series = _steady()
    times, rpm = series["did.ENGINE_SPEED"]
    # two thirds of the samples at 0.3 m, a third spoiled (rpm 10 % low -> radius 10 % larger)
    series["did.ENGINE_SPEED"] = (times, [v if i % 3 else v * 0.9 for i, v in enumerate(rpm)])
    assert _value(_run(series, _gear_rows()), "effective_tyre_radius")[0] == pytest.approx(0.3)
    neutral = _value(_run(_steady(), _gear_rows(gear=0.0)), "effective_tyre_radius")
    assert neutral == (None, "no_steady_samples")


def test_calibration_leaves_out_samples_without_a_good_fix_or_steady_speed():
    for series in (_steady(fix=FIX2D), _steady(accuracy=0.5), _steady(end=5000), _steady(ecu=20.0)):
        result = _run(series, _gear_rows())
        assert _value(result, "speedometer_error") == (None, "no_steady_samples")
        assert _value(result, "effective_tyre_radius") == (None, "no_steady_samples")


def test_calibration_follows_its_constants(monkeypatch):
    jittery = _steady(jitter=2.0)  # spread 4 km/h
    rows = _gear_rows()
    assert _value(_run(jittery, rows), "speedometer_error")[1] is None
    patch_const(monkeypatch, "derived_steady_speed_spread_kmh", 3.0)
    assert _value(_run(jittery, rows), "speedometer_error") == (None, "no_steady_samples")
    patch_const(monkeypatch, "derived_steady_speed_spread_kmh", 4.0)
    patch_const(monkeypatch, "derived_gnss_speed_accuracy_max_mps", 0.05)
    assert _value(_run(jittery, rows), "speedometer_error") == (None, "no_steady_samples")
    patch_const(monkeypatch, "derived_gnss_speed_accuracy_max_mps", 0.3)
    patch_const(monkeypatch, "derived_steady_min_duration_ms", 30000)
    assert _value(_run(jittery, rows), "speedometer_error") == (None, "no_steady_samples")
    patch_const(monkeypatch, "derived_steady_min_duration_ms", 10000)
    patch_const(monkeypatch, "derived_calibration_speed_min_kmh", 120.0)
    assert _value(_run(jittery, rows), "speedometer_error") == (None, "no_steady_samples")
    patch_const(monkeypatch, "derived_calibration_speed_min_kmh", 30.0)
    patch_const(monkeypatch, "gear_ratio_4", 1.5)  # the engine-side wheel speed changes
    radius = _value(_run(_steady(), rows), "effective_tyre_radius")[0]
    assert radius == pytest.approx(0.3 * 1.5 / GEAR4)


def _final_drive(result) -> dict[int, tuple[float | None, str | None]]:
    return {
        row.cell + 1: (row.value, row.flag)
        for row in result.rows
        if row.signal == "ride_final_drive_ratio"
    }


def _final_drive_inputs() -> dict:
    return {
        "did.VEHICLE_SPEED": const_series(0, 25000, 100, 80.0),
        "did.THROTTLE_POS": const_series(0, 25000, 100, 20.0),
    }


def _two_gears(ratio4: float, ratio3: float) -> list:
    times = list(range(0, 25001, 110))
    gears = [4.0 if t < 12100 else 3.0 for t in times]
    ratios = [ratio4 if t < 12100 else ratio3 for t in times]
    return [
        _out("gear_estimate", times, gears),
        _out("gearbox_ratio_measured", times, ratios),
    ]


def test_final_drive_ratio_is_the_median_per_gear_over_steady_cruise_in_one_gear(monkeypatch):
    result = _run(_final_drive_inputs(), _two_gears(GEAR4 * 1.02, 1.65 * 0.99))
    entry = result.coverage["ride_final_drive_ratio"]
    assert entry["status"] == "computed" and entry["per_gear"] and entry["gears"] == 6
    cells = _final_drive(result)
    assert cells[4][0] == pytest.approx(1.02 * SECONDARY) and cells[4][1] is None
    assert cells[3][0] == pytest.approx(0.99 * SECONDARY)
    assert cells[1] == (None, "no_steady_samples") and entry["valid_gears"] == 2
    patch_const(monkeypatch, "secondary_reduction_ratio", 3.0)
    assert _final_drive(_run(_final_drive_inputs(), _two_gears(GEAR4 * 1.02, 1.65 * 0.99)))[4][
        0
    ] == pytest.approx(1.02 * 3.0)
    patch_const(monkeypatch, "derived_steady_min_duration_ms", 20000)  # no run is long enough
    none = _run(_final_drive_inputs(), _two_gears(GEAR4 * 1.02, 1.65 * 0.99))
    assert all(v == (None, "no_steady_samples") for v in _final_drive(none).values())


def test_final_drive_ratio_outside_the_range_is_null():
    # 4th gear measured 40 % high -> 1.4 x 2.642 = 3.7 > 3.5
    cells = _final_drive(_run(_final_drive_inputs(), _two_gears(GEAR4 * 1.4, 1.65)))
    assert cells[4] == (None, "out_of_range")


# --- rider style ------------------------------------------------------------------------------


def _style_outputs(jerk: float = 5.0, brake: float = -6.0) -> list[engine.SignalOutput]:
    return [
        _out("vehicle_jerk", [0, 110, 220], [jerk, -jerk, jerk]),
        _out("braking_event", [500], [brake]),
        _out("shift_event", [], []),
    ]


def _throttle_ramp(rate_pct_s: float, rpm: float = 3000.0) -> dict:
    return {
        "did.THROTTLE_POS": ramp(0, 1000, 100, lambda t: rate_pct_s * t / 1000.0),
        "did.ENGINE_SPEED": const_series(0, 8000, 100, rpm),
    }


def test_aggressiveness_is_the_mean_of_the_clamped_features(monkeypatch):
    # throttle 200 %/s (ref 200) -> 1; jerk 5 (ref 10) -> 0.5; braking 6 (ref 6) -> 1
    result = _run(_throttle_ramp(200.0), _style_outputs())
    assert _value(result, "ride_aggressiveness_score")[0] == pytest.approx(100 * (1 + 0.5 + 1) / 3)
    over = _run(_throttle_ramp(600.0), _style_outputs(jerk=50.0, brake=-20.0))
    assert _value(over, "ride_aggressiveness_score")[0] == pytest.approx(100.0)  # clamped
    patch_const(monkeypatch, "ride_aggressiveness_score_jerk_ref_mps3", 5.0)
    again = _run(_throttle_ramp(200.0), _style_outputs())
    assert _value(again, "ride_aggressiveness_score")[0] == pytest.approx(100.0)
    patch_const(monkeypatch, "ride_aggressiveness_score_decel_ref_mps2", 12.0)
    last = _run(_throttle_ramp(200.0), _style_outputs())
    assert _value(last, "ride_aggressiveness_score")[0] == pytest.approx(100 * (1 + 1 + 0.5) / 3)


def test_aggressiveness_shift_feature_is_the_rpm_at_the_start_of_the_upshifts(monkeypatch):
    # an upshift 7000 -> 5000 rpm (row at 5000 ms, 440 ms long: starts at 4560) and a downshift
    rpm = ramp(0, 8000, 100, lambda t: 7000.0 if t < 4800 else 5000.0 if t < 6800 else 8000.0)
    series = {**_throttle_ramp(200.0), "did.ENGINE_SPEED": rpm}
    shifts = _out("shift_event", [5000, 7000], [440.0, 440.0])  # the second one is a downshift
    outputs = [_out("vehicle_jerk", [0], [None]), _out("braking_event", [], []), shifts]
    only_shift_and_throttle = _value(_run(series, outputs), "ride_aggressiveness_score")[0]
    assert only_shift_and_throttle == pytest.approx(100.0)  # (1 + 7000 / 7000) / 2
    patch_const(monkeypatch, "ride_aggressiveness_score_shift_rpm_ref", 14000.0)
    assert _value(_run(series, outputs), "ride_aggressiveness_score")[0] == pytest.approx(75.0)


def test_aggressiveness_ignores_features_without_data_and_is_invalid_without_any():
    quiet = [
        _out("vehicle_jerk", [0], [None]),
        _out("braking_event", [], []),
        _out("shift_event", [], []),
    ]
    only_throttle = _run(_throttle_ramp(100.0), quiet)
    assert _value(only_throttle, "ride_aggressiveness_score")[0] == pytest.approx(50.0)
    flat = {**_throttle_ramp(0.0), "did.THROTTLE_POS": const_series(0, 1000, 100, 20.0)}
    assert _value(_run(flat, quiet), "ride_aggressiveness_score") == (None, "no_data")


def test_cornering_aggressiveness(monkeypatch):
    lateral = _out("lateral_accel", [0, 110, 220], [3.0, -3.0, 3.0])
    lean = {"sensor.lean_angle": const_series(0, 1000, 100, -20.0)}
    assert _value(_run(lean, [lateral]), "ride_cornering_aggressiveness")[0] == pytest.approx(50.0)
    patch_const(monkeypatch, "ride_cornering_aggressiveness_lean_ref_deg", 20.0)
    assert _value(_run(lean, [lateral]), "ride_cornering_aggressiveness")[0] == pytest.approx(75.0)
    empty = _out("lateral_accel", [0], [None])
    assert _value(_run(lean, [empty]), "ride_cornering_aggressiveness") == (None, "no_data")


# --- ECU and bus health -----------------------------------------------------------------------


def test_can_error_count_sums_the_positive_increments_of_both_levels():
    times = [0, 100, 200, 300]
    series = {
        "sensor.can_tx_error_count": (times, [0.0, 1.0, 1.0, 3.0]),
        "sensor.can_rx_error_count": (times, [5.0, 5.0, 7.0, 6.0]),
    }
    assert _value(_run(series), "ride_can_error_count") == (5.0, None)  # 3 + 2, the drop adds 0
    flat = {k: (times, [255.0] * 4) for k in series}
    assert _value(_run(flat), "ride_can_error_count") == (0.0, None)  # saturated: nothing


def test_unanswered_did_count_restarts_its_baseline_after_a_reboot_and_saturates():
    times = [0, 100, 200, 300, 400]
    series = {"sensor.unanswered_did_count": (times, [0.0, 2.0, 5.0, 1.0, 4.0])}
    assert _value(_run(series), "ride_unanswered_did_count") == (8.0, None)  # 5 + (4 - 1)
    big = {"sensor.unanswered_did_count": ([0, 100], [0.0, 1000.0])}
    assert _value(_run(big), "ride_unanswered_did_count") == (255.0, None)


def _nrc78(rows: list[tuple[int, float, float]]) -> dict:
    times = [t for t, _, _ in rows]
    return {
        "sensor.tester_rtt_did": (times, [d for _, d, _ in rows]),
        "sensor.tester_nrc78_count": (times, [c for _, _, c in rows]),
    }


def test_tester_nrc78_count_sums_the_per_did_deltas_of_the_rotation():
    rows = [
        (0, 0xF40C, 1.0),
        (100, 0xF40D, 10.0),
        (200, 0xF40C, 3.0),
        (300, 0xF40D, 14.0),
        (400, 0xF40C, 4.0),
    ]
    assert _value(_run(_nrc78(rows)), "ride_tester_nrc78_count") == (7.0, None)  # 3 + 4


def test_tester_nrc78_count_restarts_a_did_after_a_reboot_and_skips_did_zero():
    rows = [
        (0, 1.0, 5.0),
        (100, 0.0, 99.0),  # no record: skipped
        (200, 1.0, 9.0),
        (300, 1.0, 2.0),  # reboot: 4 kept, restart at 2
        (400, 2.0, 7.0),
        (500, 1.0, 6.0),  # (6 - 2) + 4
        (600, 0.0, 0.0),
    ]
    assert _value(_run(_nrc78(rows)), "ride_tester_nrc78_count") == (8.0, None)
    assert _value(_run(_nrc78([(0, 0.0, 3.0), (100, 0.0, 9.0)])), "ride_tester_nrc78_count") == (
        0.0,
        None,
    )


def test_tester_nrc78_count_missing_sensor_and_saturation():
    only_counts = {"sensor.tester_nrc78_count": ([0, 100], [0.0, 1.0])}
    entry = _run(only_counts).coverage["ride_tester_nrc78_count"]
    assert entry["status"] == "missing_inputs"
    assert entry["missing"] == ["sensor.tester_rtt_did"]
    big = _nrc78([(0, 1.0, 0.0), (100, 1.0, 100000.0)])
    assert _value(_run(big), "ride_tester_nrc78_count") == (65535.0, None)


class _SteadyEnv:
    """The three constants and the one feed `_steady_runs` reads."""

    def __init__(self, speeds: list[float]) -> None:
        self.speed = SimpleNamespace(
            times=[i * 100 for i in range(len(speeds))], values=speeds, stale_after_ms=1000
        )

    def const(self, name: str) -> float:
        return {
            "const.derived_steady_speed_spread_kmh": 3.0,
            "const.derived_steady_min_duration_ms": 1000.0,
            "const.derived_calibration_speed_min_kmh": 30.0,
        }[name]

    def feed(self, _name: str) -> SimpleNamespace:
        return self.speed


def test_a_steady_run_compares_with_its_own_extremes_only():
    # 80 -> 83 fits the spread of 3; 84 breaks it, and the next run starts at 84, not at 80
    speeds = [80.0] * 11 + [83.0] * 5 + [84.0] * 11 + [86.5] * 5 + [87.5] * 11
    runs = [run for run, _gear in d103_summaries._steady_runs(_SteadyEnv(speeds))]
    assert [(run[0][1], run[-1][1], len(run)) for run in runs] == [
        (80.0, 83.0, 16),
        (84.0, 86.5, 16),
        (87.5, 87.5, 11),
    ]


def test_a_steady_run_ends_at_the_minimum_speed():
    assert d103_summaries._steady_runs(_SteadyEnv([32.0] * 20 + [30.0] * 5)) == []


def test_an_hour_of_cruising_is_one_run():
    runs = d103_summaries._steady_runs(_SteadyEnv([100.0, 101.0] * 18_000))
    assert [len(run) for run, _gear in runs] == [36_000]
