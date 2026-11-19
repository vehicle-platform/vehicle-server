"""D-079 health-window summaries on synthetic rides (no real data)."""

from __future__ import annotations

import math

import pytest

from vehicle_server.defs import vehicle_derived
from vehicle_server.derived import engine, health_windows, summary
from vehicle_server.derived.health_window_summaries import FLAG_NO_WINDOW
from vehicle_server.derived.health_windows import WindowInstance

from .derived_helpers import FakeInputs, const_series, patch_const

SPECS = vehicle_derived.SIGNALS
AMB = 20.0
TAU_S = 300.0
TAU_MS = TAU_S * 1000.0


def _run(series: dict, outputs: list[engine.SignalOutput] | None = None):
    return summary.evaluate(FakeInputs(series), engine.Evaluation(outputs=outputs or []))


def _value(result, name: str) -> tuple[float | None, str | None]:
    entry = result.coverage[name]
    assert entry["status"] == "computed", entry
    return entry["value"], entry["flag"]


def _ride():
    rpm_times = list(range(0, 3_001, 100))
    rpm_values = [0.0] * len(rpm_times[:-1]) + [1_200.0]
    for t in range(3_100, 30_000, 100):
        rpm_times.append(t)
        rpm_values.append(1_200.0 if t < 16_500 else 1_300.0)
    rpm_times.append(30_000)
    rpm_values.append(0.0)
    for t in range(30_100, 91_001, 100):
        rpm_times.append(t)
        rpm_values.append(0.0)

    coolant_times = list(range(0, 30_001, 1_000))
    coolant_values = [85.0] * len(coolant_times)
    for t in range(31_000, 91_001, 1_000):
        coolant_times.append(t)
        coolant_values.append(AMB + (85.0 - AMB) * math.exp(-(t - 30_000) / TAU_MS))

    ambient_times = list(range(0, 90_001, 5_000)) + [91_000]
    map_times = list(range(0, 91_001, 1_000))
    map_values = [110.0 if 17_000 <= t <= 30_000 else 100.0 for t in map_times]
    stft_times = [*range(3_000, 16_001, 1_000), 16_500, *range(17_000, 30_000, 1_000)]
    stft_values = [4.0 if t < 16_500 else 6.0 for t in stft_times]

    series = {
        "did.ENGINE_SPEED": (rpm_times, rpm_values),
        "did.COOLANT_TEMP": (coolant_times, coolant_values),
        "did.AMBIENT_AIR_TEMP": (ambient_times, [AMB] * len(ambient_times)),
        "did.INTAKE_AIR_TEMP": const_series(0, 91_000, 1_000, 80.0),
        "did.INTAKE_MAP": (map_times, map_values),
        "did.BAROMETRIC_PRESSURE": const_series(0, 91_000, 1_000, 100.0),
        "did.BATTERY_VOLTAGE": const_series(0, 91_000, 1_000, 12.6),
        "did.SHORT_TERM_FUEL_TRIM_B1": (stft_times, stft_values),
        "did.VEHICLE_SPEED": const_series(0, 91_000, 100, 0.0),
        "did.THROTTLE_POS": const_series(0, 91_000, 1_000, 10.0),
    }
    gear = engine.SignalOutput(
        "gear_estimate",
        SPECS["gear_estimate"]["unit"],
        list(range(0, 91_001, 1_000)),
        [0.0] * 92,
        [None] * 92,
    )
    return series, [gear]


def test_every_computed_window_signal_on_one_synthetic_ride():
    series, outputs = _ride()
    result = _run(series, outputs)

    expected = {
        "window_key_on_rest_voltage": 12.6,
        "window_key_on_sensor_spread": 65.0,
        "window_key_on_map_baro_delta": 0.0,
        "window_key_on_warm_restart": 1.0,
        "window_key_on_count": 1.0,
        "window_crank_count": 1.0,
        "window_warm_idle_rpm_spread": 100.0,
        "window_warm_idle_rpm_drift": 100.0,
        "window_warm_idle_map_spread": 10.0,
        "window_warm_idle_stft_mean": 5.0,
        "window_warm_idle_stft_std": math.sqrt(28.0 / 27.0),
        "window_warm_idle_count": 1.0,
        "window_cruise_count": 0.0,
        "window_post_stop_coolant_start": 85.0,
        "window_post_stop_coolant_end": AMB + (85.0 - AMB) * math.exp(-61.0 / TAU_S),
        "window_post_stop_coolant_tau": TAU_S,
        "window_post_stop_count": 1.0,
    }
    for name, value in expected.items():
        assert _value(result, name) == (pytest.approx(value), None), name
    assert _value(result, "window_post_stop_coolant_tau")[0] == pytest.approx(TAU_S, rel=1e-6)


def test_evaluation_keeps_the_window_results_the_scalars_use():
    result = _run(*_ride())

    warm = result.windows["W3_WARM_IDLE"]
    assert warm.first_qualifying == WindowInstance(3_000, 30_000, "condition", True)
    assert warm.qualifying_count == 1
    assert _value(result, "window_warm_idle_rpm_spread") == (100.0, None)
    assert _value(result, "window_warm_idle_count") == (1.0, None)


def test_no_qualifying_window_reports_no_window():
    result = _run(
        {
            "did.BATTERY_VOLTAGE": const_series(0, 2_000, 1_000, 12.6),
            "did.ENGINE_SPEED": const_series(0, 2_000, 1_000, 1_200.0),
        }
    )

    assert _value(result, "window_key_on_rest_voltage") == (None, FLAG_NO_WINDOW)
    assert _value(result, "window_key_on_count") == (0.0, None)


def test_out_of_range_value_is_null_not_clamped():
    result = _run(
        {
            "did.BATTERY_VOLTAGE": const_series(0, 2_000, 100, 20.0),
            "did.ENGINE_SPEED": const_series(0, 2_000, 100, 0.0),
        }
    )

    assert _value(result, "window_key_on_rest_voltage") == (None, "out_of_range")


def test_cold_soak_constant_patch_changes_warm_restart(monkeypatch):
    series, outputs = _ride()
    assert _value(_run(series, outputs), "window_key_on_warm_restart") == (1.0, None)

    patch_const(monkeypatch, "window_cold_soak_max_delta_degc", 100.0)

    assert _value(_run(series, outputs), "window_key_on_warm_restart") == (0.0, None)


def test_every_ready_window_signal_is_computed_or_has_a_specific_reason():
    computed = {
        name for name, spec in SPECS.items() if spec.get("window") and name in summary.SUMMARIES
    }
    assert len(computed) == 19
    for name in computed:
        assert name not in summary.NOT_IMPLEMENTED_REASONS

    not_computed: set[str] = set()
    for name, spec in SPECS.items():
        if (
            spec.get("window")
            and spec["ready_phase0"]
            and not spec.get("pending_inputs")
            and name not in computed
        ):
            assert summary.NOT_IMPLEMENTED_REASONS[name].startswith("definition:"), name
            not_computed.add(name)

    assert not_computed == set()


# --- W4 cruise residuals (D-106) --------------------------------------------------------------

SECONDARY = 2.642
GEAR_RATIO = {1: 3.416, 2: 2.25, 3: 1.65, 4: 1.35, 5: 1.166, 6: 1.038}
CRUISE = WindowInstance(10_000, 20_000, "condition", True)


def _output(name: str, times: list[int], values: list[float | None]) -> engine.SignalOutput:
    return engine.SignalOutput(name, SPECS[name]["unit"], times, values, [None] * len(times))


def _cruise(monkeypatch, outputs, instance: WindowInstance | None = CRUISE):
    result = health_windows.WindowResult((instance,), instance, 1) if instance else None
    monkeypatch.setattr(
        summary,
        "_window_results",
        lambda keys, *_: {k: result or health_windows.WindowResult.empty() for k in keys},
    )
    return _run({}, outputs)


def _fd_outputs(times, gears, ratios):
    return [
        _output("gear_estimate", times, gears),
        _output("gearbox_ratio_measured", times, ratios),
    ]


def test_cruise_final_drive_residual_is_the_median_of_the_in_window_estimates(monkeypatch):
    times = [5_000, 11_000, 12_000, 13_000, 14_000, 20_000, 25_000]
    gears = [3.0, 3.0, 4.0, 3.0, 4.0, 3.0, 3.0]
    # Each in-window sample measures the final drive as secondary + offset (offset x factor).
    offsets = {11_000: 0.02, 12_000: 0.10, 13_000: 0.04, 14_000: 0.06, 20_000: 9.0}
    ratios = [
        GEAR_RATIO[int(g)] * (SECONDARY + offsets.get(t, 0.3)) / SECONDARY
        for t, g in zip(times, gears, strict=True)
    ]
    result = _cruise(monkeypatch, _fd_outputs(times, gears, ratios))
    # 20_000 is the instance close by condition: excluded; 5_000 and 25_000 are outside.
    assert _value(result, "window_cruise_final_drive_residual")[0] == pytest.approx(0.05)
    assert _value(result, "window_cruise_final_drive_residual")[1] is None


def test_cruise_final_drive_residual_skips_invalid_samples_and_no_gear(monkeypatch):
    times = [11_000, 12_000, 13_000, 14_000]
    gears = [0.0, 3.0, 3.0, None]  # no_gear, valid, valid, invalid gear
    ratios = [1.0, GEAR_RATIO[3] * 1.01, None, 1.0]
    result = _cruise(monkeypatch, _fd_outputs(times, gears, ratios))
    assert _value(result, "window_cruise_final_drive_residual")[0] == pytest.approx(
        SECONDARY * 0.01
    )


def test_cruise_final_drive_residual_without_samples_or_window(monkeypatch):
    times = [11_000, 12_000]
    none_valid = _fd_outputs(times, [0.0, 0.0], [1.0, 1.0])
    result = _cruise(monkeypatch, none_valid)
    assert _value(result, "window_cruise_final_drive_residual") == (None, "no_data")
    stale_gear = _fd_outputs([5_000, 12_000], [3.0, 3.0], [1.0, 1.0])
    stale_gear[0].times[:] = [1_000, 2_000]  # latest gear row is older than its stale limit
    result = _cruise(monkeypatch, stale_gear)
    assert _value(result, "window_cruise_final_drive_residual") == (None, "no_data")
    result = _cruise(monkeypatch, none_valid, instance=None)
    assert _value(result, "window_cruise_final_drive_residual") == (None, FLAG_NO_WINDOW)


def test_cruise_final_drive_residual_close_by_max_duration_keeps_the_boundary(monkeypatch):
    instance = WindowInstance(10_000, 20_000, "max_duration", True)
    times = [10_000, 20_000]
    ratios = [GEAR_RATIO[3] * 1.01, GEAR_RATIO[3] * 1.03]
    result = _cruise(monkeypatch, _fd_outputs(times, [3.0, 3.0], ratios), instance)
    assert _value(result, "window_cruise_final_drive_residual")[0] == pytest.approx(
        SECONDARY * 0.02
    )


def test_cruise_ve_residual_is_the_in_window_mean_minus_the_reference(monkeypatch):
    times = [5_000, 11_000, 12_000, 13_000, 20_000]
    values = [10.0, 80.0, None, 90.0, 99.0]
    outputs = [_output("volumetric_efficiency", times, values)]
    result = _cruise(monkeypatch, outputs)
    assert _value(result, "window_cruise_ve_residual")[0] == pytest.approx(0.0)  # 85 - 85
    patch_const(monkeypatch, "intake_flow_residual_ve_reference_pct", 80.0)
    result = _cruise(monkeypatch, outputs)
    assert _value(result, "window_cruise_ve_residual")[0] == pytest.approx(5.0)


def test_cruise_ve_residual_without_samples_or_window(monkeypatch):
    outputs = [_output("volumetric_efficiency", [5_000, 12_000], [90.0, None])]
    assert _value(_cruise(monkeypatch, outputs), "window_cruise_ve_residual") == (
        None,
        "no_data",
    )
    assert _value(_cruise(monkeypatch, outputs, instance=None), "window_cruise_ve_residual") == (
        None,
        FLAG_NO_WINDOW,
    )
