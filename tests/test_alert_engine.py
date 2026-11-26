"""D-129 alert engine: synthetic sample streams only (no recorded or real data)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import pytest

from vehicle_server.alerts import engine as eng
from vehicle_server.alerts.engine import AlertEngine, AlertEvent, slope_per_min
from vehicle_server.defs import alert_rules

RULES = alert_rules.ALERT_RULES_BY_ID
COOLANT_HOT = "ALR-001"
LOW_BATT = "ALR-002"
HIGH_BATT = "ALR-003"
DROPOUT = "ALR-004"
RISING = "ALR-005"

Signals = dict[str, Callable[[float], float | None]]


def healthy(t: float) -> Signals:
    return {}


BASE: Signals = {
    "did.ENGINE_SPEED": lambda t: 3000.0,
    "did.VEHICLE_SPEED": lambda t: 40.0,
    "did.COOLANT_TEMP": lambda t: 90.0,
    "did.BATTERY_VOLTAGE": lambda t: 14.1,
}


def run(
    e: AlertEngine,
    start: float,
    end: float,
    overrides: Signals | None = None,
    dt: float = 0.5,
) -> list[AlertEvent]:
    """Feeds BASE (with overrides; a function returning None omits that sample)."""
    funcs = {**BASE, **(overrides or {})}
    out: list[AlertEvent] = []
    steps = int(round((end - start) / dt))
    for i in range(steps + 1):
        t = start + i * dt
        sample = {n: v for n, f in funcs.items() if (v := f(t)) is not None}
        out += e.feed(t, sample)
    return out


def kinds(events: list[AlertEvent], rule_id: str | None = None) -> list[str]:
    return [ev.kind for ev in events if rule_id is None or ev.rule_id == rule_id]


def test_rules_come_from_defs_only() -> None:
    e = AlertEngine()
    assert {r.id for r in e.rules} == set(RULES)
    assert e.signals == {
        "did.COOLANT_TEMP",
        "did.BATTERY_VOLTAGE",
        "did.ENGINE_SPEED",
        "did.VEHICLE_SPEED",
    }


def test_unknown_and_nonfinite_samples_are_ignored() -> None:
    e = AlertEngine()
    assert e.feed(0.0, {"did.FUEL_LEVEL": 5.0, "did.COOLANT_TEMP": float("nan")}) == []
    assert not e.active  # nothing relevant was accepted: no ride started
    assert e.feed(1.0, {"did.COOLANT_TEMP": True}) == []  # a bool is not a measurement
    assert not e.active


def test_healthy_ride_is_silent() -> None:
    e = AlertEngine()
    assert run(e, 0, 600) == []


def test_above_fires_after_sustain_and_clears_after_hysteresis() -> None:
    e = AlertEngine()
    hot = {"did.COOLANT_TEMP": lambda t: 120.0 if 20 <= t < 100 else 90.0}
    events = run(e, 0, 200, hot)
    rule = RULES[COOLANT_HOT]
    fired = [ev for ev in events if ev.kind == "alert"]
    assert len(fired) == 1
    assert fired[0].rule_id == COOLANT_HOT
    assert 20 + rule.sustain_s <= fired[0].ts <= 20 + rule.sustain_s + 1.0
    assert fired[0].value == 120.0 and fired[0].unit == "degC"
    assert fired[0].severity == "critical" and fired[0].speak is True
    assert fired[0].text == rule.text
    cleared = [ev for ev in events if ev.kind == "clear"]
    assert len(cleared) == 1 and cleared[0].reason == "recovered"
    assert 100 <= cleared[0].ts <= 100 + eng.CLEAR_HOLD_MAX_S + 1.0
    assert e.phase(COOLANT_HOT) == eng.IDLE


def test_breach_shorter_than_sustain_never_fires() -> None:
    e = AlertEngine()
    spike = {"did.COOLANT_TEMP": lambda t: 120.0 if 20 <= t < 28 else 90.0}  # 8 s < 10 s
    assert run(e, 0, 100, spike) == []


def test_flapping_around_threshold_does_not_fire() -> None:
    e = AlertEngine()
    thr = RULES[COOLANT_HOT].threshold
    assert thr is not None
    flap = {"did.COOLANT_TEMP": lambda t: thr + (1.0 if int(t) % 2 == 0 else -1.0)}
    assert run(e, 0, 300, flap) == []


def test_flapping_after_firing_stays_one_alert_inside_the_hysteresis_band() -> None:
    e = AlertEngine()
    thr = RULES[COOLANT_HOT].threshold
    assert thr is not None

    def temp(t: float) -> float:
        if t < 20:
            return 90.0
        if t < 40:
            return thr + 5.0  # fires
        return thr + (1.0 if int(t) % 2 == 0 else -1.0)  # in the dead band below the threshold

    events = run(e, 0, 200, {"did.COOLANT_TEMP": temp})
    assert kinds(events) == ["alert"]  # no clear, no second alert
    assert e.phase(COOLANT_HOT) == eng.FIRING


def test_noisy_signal_far_above_threshold_fires_once() -> None:
    e = AlertEngine()
    rng = random.Random(7)
    noisy = {"did.COOLANT_TEMP": lambda t: 118.0 + rng.uniform(-2, 2)}
    events = run(e, 0, 300, noisy)
    assert kinds(events, COOLANT_HOT) == ["alert"]


def test_clear_interrupted_by_new_breach_returns_to_firing_without_new_alert() -> None:
    e = AlertEngine()
    thr = RULES[COOLANT_HOT].threshold
    assert thr is not None

    def temp(t: float) -> float:
        if t < 20:
            return 90.0
        if t < 40:
            return thr + 8.0
        if t < 42:
            return thr - 20.0  # clear condition for 2 s only (< hold)
        return thr + 8.0

    events = run(e, 0, 120, {"did.COOLANT_TEMP": temp})
    assert kinds(events) == ["alert"]
    assert e.phase(COOLANT_HOT) == eng.FIRING


def test_cooldown_blocks_a_second_alert_then_releases() -> None:
    e = AlertEngine()
    rule = RULES[COOLANT_HOT]

    def temp(t: float) -> float:
        # two hot episodes: the second ends its sustain inside the cooldown
        return 120.0 if (10 <= t < 40 or 70 <= t < 400) else 90.0

    events = run(e, 0, 400, {"did.COOLANT_TEMP": temp})
    fired = [ev for ev in events if ev.kind == "alert"]
    assert len(fired) == 2
    assert fired[1].ts - fired[0].ts >= rule.cooldown_s


def test_per_ride_spoken_cap_then_banner_only() -> None:
    e = AlertEngine()
    rule = RULES[COOLANT_HOT]
    assert rule.max_spoken_per_ride == 2

    def temp(t: float) -> float:
        phase = int(t // 300) % 2  # hot 300 s, cool 300 s, ... (cooldown 180 s is over)
        return 120.0 if phase == 0 else 90.0

    events = run(e, 0, 1500, {"did.COOLANT_TEMP": temp}, dt=1.0)
    fired = [ev for ev in events if ev.kind == "alert"]
    assert len(fired) == 3
    assert [ev.speak for ev in fired] == [True, True, False]


def test_p2_is_never_spoken() -> None:
    e = AlertEngine()
    events = run(e, 0, 200, {"did.ENGINE_SPEED": lambda t: None if 20 <= t < 60 else 3000.0})
    fired = [ev for ev in events if ev.kind == "alert"]
    assert [f.rule_id for f in fired] == [DROPOUT]
    assert fired[0].alert_class == "P2" and fired[0].severity == "warning"
    assert fired[0].speak is False


def test_absent_fires_during_dropout_and_clears_on_first_sample() -> None:
    e = AlertEngine()
    rule = RULES[DROPOUT]
    events = run(e, 0, 120, {"did.ENGINE_SPEED": lambda t: None if 20 <= t < 60 else 3000.0})
    mine = [ev for ev in events if ev.rule_id == DROPOUT]
    assert [ev.kind for ev in mine] == ["alert", "clear"]
    assert 20 + rule.sustain_s <= mine[0].ts <= 20 + rule.sustain_s + 2.0
    assert mine[0].value is None
    assert mine[1].ts == pytest.approx(60.0, abs=0.51) and mine[1].reason == "recovered"


def test_absent_is_not_evaluated_while_the_gate_is_false() -> None:
    e = AlertEngine()
    standing = {
        "did.VEHICLE_SPEED": lambda t: 0.0,
        "did.ENGINE_SPEED": lambda t: None if t >= 20 else 3000.0,
    }
    assert kinds(run(e, 0, 120, standing), DROPOUT) == []


def test_absent_counts_from_ride_start_when_never_seen() -> None:
    e = AlertEngine()
    events = run(e, 0, 30, {"did.ENGINE_SPEED": lambda t: None})
    assert [ev.rule_id for ev in events if ev.kind == "alert"] == [DROPOUT]


def test_tick_alone_detects_a_silent_signal() -> None:
    e = AlertEngine()
    run(e, 0, 10)
    events: list[AlertEvent] = []
    # speed keeps coming, engine speed does not (a caller that only ticks cannot know speed,
    # so feed speed only and tick in between)
    for t in range(11, 40):
        events += e.feed(float(t), {"did.VEHICLE_SPEED": 40.0})
        events += e.tick(float(t) + 0.5)
    assert [ev.rule_id for ev in events if ev.kind == "alert"] == [DROPOUT]


def test_gate_false_resets_pending_and_clears_a_firing_rule() -> None:
    e = AlertEngine()
    # engine stops (rpm 0) at t=60 while the coolant is still hot
    events = run(
        e,
        0,
        120,
        {
            "did.COOLANT_TEMP": lambda t: 120.0,
            "did.ENGINE_SPEED": lambda t: 3000.0 if t < 60 else 0.0,
        },
    )
    mine = [ev for ev in events if ev.rule_id == COOLANT_HOT]
    assert [ev.kind for ev in mine] == ["alert", "clear"]
    assert mine[1].reason == "gate"


def test_pending_resets_when_the_gate_drops_mid_debounce() -> None:
    e = AlertEngine()
    late = {
        "did.COOLANT_TEMP": lambda t: 120.0 if t >= 20 else 90.0,
        "did.ENGINE_SPEED": lambda t: 0.0 if 26 <= t < 28 else 3000.0,
    }
    # pending 20..26 (6 s), reset by the gate at 26, restarted at 28 -> would fire at 38
    assert kinds(run(e, 0, 36, late), COOLANT_HOT) == []
    assert kinds(run(e, 36.5, 40, late), COOLANT_HOT) == ["alert"]


def test_low_battery_below_condition() -> None:
    e = AlertEngine()
    rule = RULES[LOW_BATT]
    low = {"did.BATTERY_VOLTAGE": lambda t: 11.8 if 10 <= t < 120 else 14.1}
    events = run(e, 0, 200, low)
    mine = [ev for ev in events if ev.rule_id == LOW_BATT]
    assert [ev.kind for ev in mine] == ["alert", "clear"]
    assert 10 + rule.sustain_s <= mine[0].ts <= 10 + rule.sustain_s + 1
    assert mine[0].value == pytest.approx(11.8) and mine[0].unit == "V"


def test_low_battery_dead_band_keeps_firing() -> None:
    e = AlertEngine()
    rule = RULES[LOW_BATT]
    assert rule.threshold is not None and rule.clear_hysteresis is not None
    mid = rule.threshold + rule.clear_hysteresis / 2  # above the threshold, below the clear level

    def volts(t: float) -> float:
        return 11.8 if t < 60 else mid

    events = run(e, 0, 200, {"did.BATTERY_VOLTAGE": volts})
    assert kinds(events, LOW_BATT) == ["alert"]


def test_rate_above_fires_on_a_steady_rise_and_not_on_a_slow_one() -> None:
    e = AlertEngine()
    rule = RULES[RISING]
    assert rule.threshold == 2.0 and rule.rate_window_s == 60
    # 3 degC/min rise from a warm 85 degC (engine running, warm gate holds); stays < 110
    rise = {"did.COOLANT_TEMP": lambda t: 85.0 + 3.0 * t / 60.0}
    events = run(e, 0, 400, rise, dt=1.0)
    mine = [ev for ev in events if ev.rule_id == RISING]
    assert mine and mine[0].kind == "alert"
    assert mine[0].value == pytest.approx(3.0, abs=0.05)
    assert mine[0].unit == "degC/min" and mine[0].speak is False
    slow = AlertEngine()
    gentle = {"did.COOLANT_TEMP": lambda t: 85.0 + 1.0 * t / 60.0}
    assert kinds(run(slow, 0, 400, gentle, dt=1.0), RISING) == []


def test_rate_rule_needs_the_gate_warm() -> None:
    e = AlertEngine()
    cold_rise = {"did.COOLANT_TEMP": lambda t: 20.0 + 5.0 * t / 60.0}  # warm-up below 80 degC
    assert kinds(run(e, 0, 600, cold_rise, dt=1.0), RISING) == []


def test_rate_rule_ignores_a_short_history() -> None:
    e = AlertEngine()
    rise = {"did.COOLANT_TEMP": lambda t: 85.0 + 10.0 * t / 60.0}
    # only 30 s of data is less than 80 % of the 60 s window
    assert kinds(run(e, 0, 30, rise, dt=1.0), RISING) == []


def test_rate_rule_clears_when_the_slope_flattens() -> None:
    e = AlertEngine()
    shape = {"did.COOLANT_TEMP": lambda t: 85.0 + 3.0 * min(t, 200.0) / 60.0}
    events = run(e, 0, 500, shape, dt=1.0)
    mine = [ev for ev in events if ev.rule_id == RISING]
    assert [ev.kind for ev in mine] == ["alert", "clear"]


def test_ride_gap_ends_the_ride_clears_and_resets_counters() -> None:
    e = AlertEngine()
    hot = {"did.COOLANT_TEMP": lambda t: 120.0}
    first = run(e, 0, 40, hot)
    assert kinds(first, COOLANT_HOT) == ["alert"]
    assert e.ride_count == 1
    # silence, then a sample after >= 60 s: the old ride is closed first
    resumed = e.feed(40.0 + eng.RIDE_GAP_S, {"did.COOLANT_TEMP": 120.0, "did.ENGINE_SPEED": 3000.0})
    assert [(ev.kind, ev.reason) for ev in resumed] == [("clear", "ride_end")]
    assert e.ride_count == 2 and e.active
    # new ride: cooldown and the spoken counter are fresh, the same breach fires again
    again = run(e, 100.0, 140.0, hot)
    fired = [ev for ev in again if ev.kind == "alert"]
    assert len(fired) == 1 and fired[0].speak is True


def test_tick_ends_the_ride_after_silence() -> None:
    e = AlertEngine()
    run(e, 0, 40, {"did.COOLANT_TEMP": lambda t: 120.0})
    assert e.active
    events = e.tick(40.0 + eng.RIDE_GAP_S + 1)
    assert [(ev.kind, ev.reason) for ev in events] == [("clear", "ride_end")]
    assert not e.active
    assert e.tick(500.0) == []


def test_out_of_order_sample_is_ignored() -> None:
    e = AlertEngine()
    run(e, 0, 5)
    assert e.feed(2.0, {"did.COOLANT_TEMP": 200.0}) == []
    assert e._last["did.COOLANT_TEMP"][1] == 90.0


def test_determinism_same_stream_same_events() -> None:
    def once() -> list[AlertEvent]:
        e = AlertEngine()
        rng = random.Random(3)
        ov: Signals = {
            "did.COOLANT_TEMP": lambda t: 100.0 + 25.0 * math.sin(t / 40.0) + rng.uniform(-1, 1),
            "did.BATTERY_VOLTAGE": lambda t: 13.0 + 2.0 * math.sin(t / 30.0),
        }
        return run(e, 0, 900, ov, dt=0.5)

    assert once() == once()


def test_stale_gate_stops_evaluation() -> None:
    """A gate signal that stops arriving (stale) makes its gate false."""
    e = AlertEngine()
    events = run(e, 0, 60, {"did.COOLANT_TEMP": lambda t: 120.0})
    assert kinds(events, COOLANT_HOT) == ["alert"]
    # engine speed stops; coolant keeps coming: the gate goes false after the stale window
    more = run(
        e,
        60.5,
        90,
        {"did.COOLANT_TEMP": lambda t: 120.0, "did.ENGINE_SPEED": lambda t: None},
    )
    clears = [ev for ev in more if ev.rule_id == COOLANT_HOT]
    assert [ev.reason for ev in clears] == ["gate"]


def test_slope_per_min_exact() -> None:
    assert slope_per_min([(0.0, 0.0), (30.0, 1.0), (60.0, 2.0)]) == pytest.approx(2.0)
    assert slope_per_min([(5.0, 7.0), (5.0, 7.0)]) == 0.0


def test_stale_after_comes_from_defs_with_a_floor() -> None:
    assert eng.stale_after_s("did.VEHICLE_SPEED") == eng.MIN_STALE_S
    assert eng.stale_after_s("did.COOLANT_TEMP") == pytest.approx(2.4)
    assert eng.stale_after_s("derived.whatever") == eng.DERIVED_STALE_S
