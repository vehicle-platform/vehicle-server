"""D-105 class-B summaries: the coast-down drag area and rolling resistance.

Rule (D-105, provisional) of the two defs descriptions. During a coast the IMU longitudinal
axis reads f_x = dv/dt + g * sin(grade) (+ a per-ride offset), so
-m * (f_x - offset) = F_roll + CdA * 0.5 * rho * v^2 and the grade cancels. One ordinary
least-squares fit over the coast ticks of the ride gives both signals.

Ticks are the rows of the vehicle_accel grid. Every needed input of a tick must be fresh
(its own stale_after_ms) and valid, otherwise the tick is neither a coast nor a moving tick;
a tick that is not a coast tick breaks the coast. The IMU value of a tick is the mean of the
samples in (t - period_ms, t] (period_ms of vehicle_accel); the newest sample must be fresh.
Every threshold, mass and enum code comes from the defs; standard gravity is the server's
STANDARD_GRAVITY_MPS2.
"""

from __future__ import annotations

import math
import sys
from bisect import bisect_left
from dataclasses import dataclass
from statistics import median

from vehicle_server.defs import vehicle_derived
from vehicle_server.derived.context import (
    FLAG_INSUFFICIENT_SAMPLES,
    Feed,
    InputInvalid,
)
from vehicle_server.derived.d103_common import CLUTCH_DISENGAGED, MOVING_NEUTRAL
from vehicle_server.derived.d103_summaries import _Derived, _fresh
from vehicle_server.derived.formulas import Outcome
from vehicle_server.derived.inputs import STANDARD_GRAVITY_MPS2
from vehicle_server.derived.summary import SummaryEnv, _summary

FLAG_SPEED_SPREAD = "speed_spread"
FLAG_NO_OFFSET = "no_offset"
FLAG_SINGULAR_FIT = "singular_fit"

_SPEED = "did.VEHICLE_SPEED"
_ACCEL = "derived.vehicle_accel"
_CLUTCH = "derived.clutch_state"
_NEUTRAL = "derived.neutral_coasting_state"
_DENSITY = "derived.air_density"
_GRADE = "derived.road_grade"
_IMU_X = "sensor.imu_accel_x"

# Unit conversions and the geometry of a grade in percent (not vehicle data).
_KMH_PER_MPS = 3.6
_PERCENT = 100.0


@dataclass(frozen=True)
class Fit:
    """The coast-down fit of a ride: F_roll (N) and CdA (m2)."""

    rolling_resistance: float
    cda: float


def _imu_mean(feed: Feed, t: int, period_ms: int) -> float | None:
    """Mean of the valid samples in (t - period_ms, t]; None without one or when the newest
    sample at or before t is stale."""
    last = feed.latest(t)
    if last < 0 or t - feed.times[last] > feed.stale_after_ms:
        return None
    first = bisect_left(feed.times, t - period_ms + 1)
    samples = [v for v in feed.values[first : last + 1] if v is not None]
    return sum(samples) / len(samples) if samples else None


def _ols(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """(intercept, slope) of y = a + b * x by ordinary least squares; None if x has no spread."""
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    if not sxx > sys.float_info.epsilon * sum(x * x for x, _ in points):
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sxx
    return mean_y - slope * mean_x, slope


def fit_coast_down(env: SummaryEnv) -> Fit:
    """The ride's fit; raises InputInvalid with the NA flag of the D-105 rule otherwise."""
    wet_mass, rider = (
        env.const("const.vehicle_wet_mass_kg"),
        env.const("const.rider_mass_default_kg"),
    )
    moving_min = env.const("const.derived_moving_speed_min_kmh")
    speed_min = env.const("const.coast_down_speed_min_kmh")
    speed_max = env.const("const.coast_down_speed_max_kmh")
    min_segment_ms = env.const("const.coast_down_min_segment_ms")
    min_samples = env.const("const.coast_down_min_samples")
    min_spread = env.const("const.coast_down_min_speed_spread_kmh")

    accel_spec = vehicle_derived.SIGNALS["vehicle_accel"]
    period_ms, accel_stale = accel_spec["period_ms"], accel_spec["stale_after_ms"]
    ticks, accel = env.rows(_ACCEL)
    speed_feed, imu_feed = env.feed(_SPEED), env.feed(_IMU_X)
    clutch, neutral = _Derived(env, _CLUTCH), _Derived(env, _NEUTRAL)
    density, grade = _Derived(env, _DENSITY), _Derived(env, _GRADE)
    mass = wet_mass + rider

    offsets: list[float] = []
    coast: list[tuple[float, float, float]] = []  # (speed km/h, air density, imu_accel_x)
    segment_start: int | None = None
    previous: int | None = None
    for t, a in zip(ticks, accel, strict=True):
        if previous is not None and t - previous > accel_stale:
            segment_start = None  # a hole in the grid breaks the coast
        previous = t
        speed = _fresh(speed_feed, t)
        imu = _imu_mean(imu_feed, t, period_ms)
        if speed is None or imu is None:
            segment_start = None
            continue
        slope = grade.at(t)
        if a is not None and slope is not None and speed > moving_min:
            offsets.append(imu - a - STANDARD_GRAVITY_MPS2 * math.sin(math.atan(slope / _PERCENT)))
        state_clutch, state_neutral, rho = clutch.at(t), neutral.at(t), density.at(t)
        is_coast = (
            state_clutch is not None
            and state_neutral is not None
            and rho is not None
            and (state_neutral == MOVING_NEUTRAL or state_clutch == CLUTCH_DISENGAGED)
            and speed_min <= speed <= speed_max
        )
        if not is_coast:
            segment_start = None
            continue
        if segment_start is None:
            segment_start = t
        if t - segment_start >= min_segment_ms:
            coast.append((speed, rho, imu))  # type: ignore[arg-type]

    if len(coast) < min_samples:
        raise InputInvalid(FLAG_INSUFFICIENT_SAMPLES)
    speeds = [c[0] for c in coast]
    if max(speeds) - min(speeds) < min_spread:
        raise InputInvalid(FLAG_SPEED_SPREAD)
    if not offsets:
        raise InputInvalid(FLAG_NO_OFFSET)
    offset = median(offsets)
    points = [
        (0.5 * rho * (speed / _KMH_PER_MPS) ** 2, -mass * (imu - offset))
        for speed, rho, imu in coast
    ]
    fitted = _ols(points)
    if fitted is None:
        raise InputInvalid(FLAG_SINGULAR_FIT)
    return Fit(rolling_resistance=fitted[0], cda=fitted[1])


@_summary("coast_down_cda")
def coast_down_cda(env: SummaryEnv) -> Outcome:
    """CdA of the ride's coast-down fit, m2 (D-105)."""
    return fit_coast_down(env).cda, None


@_summary("coast_down_rolling_resistance")
def coast_down_rolling_resistance(env: SummaryEnv) -> Outcome:
    """F_roll of the ride's coast-down fit, N (D-105)."""
    return fit_coast_down(env).rolling_resistance, None
