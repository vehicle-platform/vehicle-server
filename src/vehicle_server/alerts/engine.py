"""Deterministic evaluator of the defs alert rules (D-129, PROVISIONAL).

Pure: no I/O, no clock, no threads. A caller feeds decoded samples with their time in seconds
(`feed`) and lets time pass without samples (`tick`); both return the events (`alert`, `clear`)
that became true at that time. The same stream always gives the same events, so a stored ride
can be replayed through the very engine that ran live (D-129 item 3).

Invariant 2: only the rules, gates and signals of `vehicle_defs.alert_rules` exist here. A
sample whose name is neither a rule signal nor a gate signal is ignored; no threshold, window
or text is written in this module. The few engine constants below are not vehicle facts:
they are the documented ride and clear-hold policy of the evaluator.

One engine serves one device. Per rule it runs a state machine:

    idle --breach--> pending --breach held sustain_s (and cooldown over)--> firing
    firing --clear condition--> clearing --clear condition held CLEAR_HOLD--> idle   (event clear)
    clearing --breach again--> firing   (no new alert)
    pending --no breach--> idle         (the debounce restarts)

- Gates (`rule.gates`): while one is false (or its signal is stale) the rule is not evaluated,
  its timers reset, and a firing rule clears with reason "gate".
- above/below: a valid, current sample beyond the threshold. Clears once the value is past
  threshold -/+ clear_hysteresis; inside that band a firing rule stays firing (no flapping).
- rate_above/rate_below: the least-squares slope (per minute) of the samples of the last
  `rate_window_s`, needing >= MIN_RATE_POINTS samples spanning >= RATE_SPAN_FRACTION of the
  window; clears like above/below on the slope.
- absent: no valid sample for `sustain_s` while the gate holds; fires at once (the sustain is the
  silence itself) and clears on the first valid sample. A signal never seen in the ride counts
  its silence from the ride start.
- Cooldown: the same rule cannot fire again before `cooldown_s` after its last firing; a breach
  that outlasts the cooldown fires when it ends.
- Spoken cap: `speak` is true for a P1 alert while fewer than `max_spoken_per_ride` of that rule
  were spoken in this ride; later firings are still emitted (banner and inbox), never spoken.
  P2 alerts are never spoken here (the client queues them until the bike stands still).
- A ride runs from the first sample after >= RIDE_GAP_S without any sample until the next such
  gap. A gap ends the ride: firing rules clear (reason "ride_end"), cooldowns and the per-ride
  counters reset.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final, Protocol

from vehicle_server.defs import alert_rules, vehicle_cl250


class AlertGate(Protocol):
    """The read-only shape of `vehicle_defs.alert_rules.AlertGate` this module uses."""

    @property
    def signal(self) -> str: ...
    @property
    def op(self) -> str: ...
    @property
    def value(self) -> float: ...


class AlertRule(Protocol):
    """The read-only shape of `vehicle_defs.alert_rules.AlertRule` this module uses."""

    @property
    def id(self) -> str: ...
    @property
    def alert_class(self) -> str: ...
    @property
    def signal(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def condition(self) -> str: ...
    @property
    def threshold(self) -> float | None: ...
    @property
    def unit(self) -> str: ...
    @property
    def rate_window_s(self) -> float | None: ...
    @property
    def sustain_s(self) -> float: ...
    @property
    def clear_hysteresis(self) -> float | None: ...
    @property
    def cooldown_s(self) -> float: ...
    @property
    def max_spoken_per_ride(self) -> int: ...
    @property
    def gates(self) -> tuple[str, ...]: ...


ALERT_GATES: Mapping[str, AlertGate] = alert_rules.ALERT_GATES
ALERT_RULES: tuple[AlertRule, ...] = alert_rules.ALERT_RULES

RIDE_GAP_S: Final = 60.0
# A signal sample counts as current for at most max(defs stale_after_ms, MIN_STALE_S): the defs
# value is the on-vehicle poll check (300 ms for speed); a network hop needs some slack.
MIN_STALE_S: Final = 1.5
DERIVED_STALE_S: Final = 5.0
# A clear needs its condition for min(sustain_s, CLEAR_HOLD_MAX_S) (absent clears at once).
CLEAR_HOLD_MAX_S: Final = 5.0
# Samples closer than this since the last evaluation are folded into one evaluation at most.
PRE_EVAL_GAP_S: Final = 0.5
MIN_RATE_POINTS: Final = 4
RATE_SPAN_FRACTION: Final = 0.8
RATE_HISTORY_POINTS: Final = 120  # samples kept per rate window (decimated)

SEVERITY = {"P1": "critical", "P2": "warning"}

IDLE, PENDING, FIRING, CLEARING = "idle", "pending", "firing", "clearing"


@dataclass(frozen=True)
class AlertEvent:
    """One engine output. `kind` is "alert" (a rule fired) or "clear" (it ended)."""

    kind: str
    rule_id: str
    alert_class: str
    severity: str
    text: str
    value: float | None
    unit: str
    ts: float
    speak: bool
    reason: str | None = None  # clear only: "recovered" | "gate" | "ride_end"
    threshold: float | None = None
    condition: str = ""
    signal: str = ""


@dataclass
class _RuleState:
    phase: str = IDLE
    since: float | None = None  # pending start, or clearing start
    last_fired: float | None = None
    spoken: int = 0
    last_value: float | None = None
    history: deque[tuple[float, float]] = field(default_factory=deque)


def stale_after_s(signal: str) -> float:
    """How long a sample of `did.X` / `derived.y` stays current, from the defs stale table."""
    kind, _, name = signal.partition(".")
    if kind == "did":
        ms = vehicle_cl250.DID_STALE_AFTER_MS.get(name)
        if ms is not None:
            return float(max(MIN_STALE_S, ms / 1000.0))
    return DERIVED_STALE_S


_OPS: dict[str, Callable[[float, float], bool]] = {
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
}


def slope_per_min(points: Iterable[tuple[float, float]]) -> float:
    """Least-squares slope of (t seconds, value) points, in value units per minute."""
    pts = list(points)
    n = len(pts)
    t0 = pts[0][0]
    mean_t = sum(t - t0 for t, _ in pts) / n
    mean_v = sum(v for _, v in pts) / n
    sxx = sum((t - t0 - mean_t) ** 2 for t, _ in pts)
    if sxx == 0.0:
        return 0.0
    sxy = sum((t - t0 - mean_t) * (v - mean_v) for t, v in pts)
    return float(sxy / sxx * 60.0)


class AlertEngine:
    """Evaluates the alert rules for one device's sample stream."""

    def __init__(
        self,
        rules: tuple[AlertRule, ...] = ALERT_RULES,
        gates: Mapping[str, AlertGate] = ALERT_GATES,
    ) -> None:
        self.rules = rules
        self.gates = gates
        used = {r.signal for r in rules}
        for rule in rules:
            used.update(gates[g].signal for g in rule.gates)
        self.signals: frozenset[str] = frozenset(used)
        self._stale = {s: stale_after_s(s) for s in self.signals}
        self._state = {r.id: _RuleState() for r in rules}
        self._last: dict[str, tuple[float, float]] = {}
        self._active = False
        self._ride_start = 0.0
        self._last_seen = 0.0  # time of the last accepted sample of any signal
        self._last_eval = 0.0
        self.ride_count = 0

    # ------------------------------------------------------------------ public

    @property
    def active(self) -> bool:
        """True between the first sample of a ride and the silence that ends it."""
        return self._active

    def phase(self, rule_id: str) -> str:
        return self._state[rule_id].phase

    def feed(self, ts: float, samples: Mapping[str, float]) -> list[AlertEvent]:
        """Accepts valid samples (`did.X` / `derived.y` -> physical value) taken at `ts`."""
        events = self._advance(ts)
        accepted = False
        for name, value in samples.items():
            if name not in self.signals or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            previous = self._last.get(name)
            if previous is not None and ts < previous[0]:
                continue  # an older sample never replaces a newer one
            if not self._active:
                self._begin_ride(ts)
            self._last[name] = (ts, float(value))
            self._record_history(name, ts, float(value))
            accepted = True
        if accepted:
            self._last_seen = max(self._last_seen, ts)
            events += self._evaluate(ts)
        return events

    def tick(self, now: float) -> list[AlertEvent]:
        """Lets time pass without samples (absent rules, stale gates, the end of a ride)."""
        events = self._advance(now, force=True)
        return events

    # ------------------------------------------------------------------ internals

    def _begin_ride(self, ts: float) -> None:
        self._active = True
        self._ride_start = ts
        self._last_seen = ts
        self._last_eval = ts
        self.ride_count += 1

    def _advance(self, now: float, force: bool = False) -> list[AlertEvent]:
        """Time passes up to `now`: end the ride after a silence, else re-evaluate."""
        if not self._active:
            return []
        if now - self._last_seen >= RIDE_GAP_S:
            return self._end_ride(now)
        if force or now - self._last_eval >= PRE_EVAL_GAP_S:
            return self._evaluate(now)
        return []

    def _end_ride(self, now: float) -> list[AlertEvent]:
        events: list[AlertEvent] = []
        for rule in self.rules:
            st = self._state[rule.id]
            if st.phase in (FIRING, CLEARING):
                events.append(self._clear_event(rule, st, now, "ride_end"))
        self._state = {r.id: _RuleState() for r in self.rules}
        self._last.clear()
        self._active = False
        return events

    def _record_history(self, name: str, ts: float, value: float) -> None:
        for rule in self.rules:
            if rule.signal != name or rule.rate_window_s is None:
                continue
            hist = self._state[rule.id].history
            spacing = rule.rate_window_s / RATE_HISTORY_POINTS
            if not hist or ts - hist[-1][0] >= spacing:
                hist.append((ts, value))
            while hist and ts - hist[0][0] > rule.rate_window_s:
                hist.popleft()

    def _current(self, signal: str, now: float) -> float | None:
        last = self._last.get(signal)
        if last is None or now - last[0] > self._stale[signal]:
            return None
        return last[1]

    def _gate_holds(self, name: str, now: float) -> bool:
        gate = self.gates[name]
        value = self._current(gate.signal, now)
        return value is not None and _OPS[gate.op](value, gate.value)

    def _rate(self, rule: AlertRule, now: float) -> float | None:
        assert rule.rate_window_s is not None
        if self._current(rule.signal, now) is None:
            return None
        hist = self._state[rule.id].history
        points = [p for p in hist if now - p[0] <= rule.rate_window_s]
        if len(points) < MIN_RATE_POINTS:
            return None
        if points[-1][0] - points[0][0] < RATE_SPAN_FRACTION * rule.rate_window_s:
            return None
        return slope_per_min(points)

    def _conditions(self, rule: AlertRule, now: float) -> tuple[bool, bool, float | None]:
        """(breach, can_clear, value compared: the sample, or the slope of a rate rule)."""
        cond = rule.condition
        if cond == "absent":
            last = self._last.get(rule.signal)
            last_ts = last[0] if last is not None else self._ride_start
            fresh = last is not None and now - last[0] <= self._stale[rule.signal]
            return now - last_ts > rule.sustain_s, fresh, None
        assert rule.threshold is not None
        hyst = rule.clear_hysteresis or 0.0
        if cond in ("above", "below"):
            value = self._current(rule.signal, now)
            if value is None:
                return False, False, None
            if cond == "above":
                return value > rule.threshold, value < rule.threshold - hyst, value
            return value < rule.threshold, value > rule.threshold + hyst, value
        rate = self._rate(rule, now)
        if rate is None:
            return False, False, None
        if cond == "rate_above":
            return rate > rule.threshold, rate < rule.threshold - hyst, rate
        return rate < rule.threshold, rate > rule.threshold + hyst, rate

    def _evaluate(self, now: float) -> list[AlertEvent]:
        self._last_eval = now
        events: list[AlertEvent] = []
        for rule in self.rules:
            st = self._state[rule.id]
            if not all(self._gate_holds(g, now) for g in rule.gates):
                if st.phase in (FIRING, CLEARING):
                    events.append(self._clear_event(rule, st, now, "gate"))
                st.phase, st.since = IDLE, None
                continue
            breach, can_clear, shown = self._conditions(rule, now)
            if shown is not None:
                st.last_value = shown
            if st.phase == IDLE and breach:
                st.phase, st.since = PENDING, now
            if st.phase == PENDING:
                if not breach:
                    st.phase, st.since = IDLE, None
                elif self._sustained(rule, st, now) and self._cooldown_over(rule, st, now):
                    events.append(self._alert_event(rule, st, now, shown))
            if st.phase == FIRING and can_clear:
                st.phase, st.since = CLEARING, now
            if st.phase == CLEARING:
                if not can_clear:
                    st.phase, st.since = FIRING, None
                elif st.since is not None and now - st.since >= self._hold(rule):
                    events.append(self._clear_event(rule, st, now, "recovered"))
                    st.phase, st.since = IDLE, None
        return events

    @staticmethod
    def _hold(rule: AlertRule) -> float:
        return 0.0 if rule.condition == "absent" else min(rule.sustain_s, CLEAR_HOLD_MAX_S)

    @staticmethod
    def _sustained(rule: AlertRule, st: _RuleState, now: float) -> bool:
        if rule.condition == "absent":
            return True  # the silence already lasted sustain_s
        return st.since is not None and now - st.since >= rule.sustain_s

    @staticmethod
    def _cooldown_over(rule: AlertRule, st: _RuleState, now: float) -> bool:
        return st.last_fired is None or now - st.last_fired >= rule.cooldown_s

    def _alert_event(
        self, rule: AlertRule, st: _RuleState, now: float, value: float | None
    ) -> AlertEvent:
        speak = rule.alert_class == "P1" and st.spoken < rule.max_spoken_per_ride
        if speak:
            st.spoken += 1
        st.phase, st.since, st.last_fired = FIRING, None, now
        return AlertEvent(
            kind="alert",
            rule_id=rule.id,
            alert_class=rule.alert_class,
            severity=SEVERITY[rule.alert_class],
            text=rule.text,
            value=value,
            unit=rule.unit,
            ts=now,
            speak=speak,
            threshold=rule.threshold,
            condition=rule.condition,
            signal=rule.signal,
        )

    def _clear_event(self, rule: AlertRule, st: _RuleState, now: float, reason: str) -> AlertEvent:
        return AlertEvent(
            kind="clear",
            rule_id=rule.id,
            alert_class=rule.alert_class,
            severity=SEVERITY[rule.alert_class],
            text=rule.text,
            value=st.last_value,
            unit=rule.unit,
            ts=now,
            speak=False,
            reason=reason,
            threshold=rule.threshold,
            condition=rule.condition,
            signal=rule.signal,
        )
