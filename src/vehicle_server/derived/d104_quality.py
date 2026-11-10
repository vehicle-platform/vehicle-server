"""data_quality_mask (D-104): the per-sample data-quality bit mask, class A, 110 ms.

The rule is the "Rule (D-104)" sentence of the signal's defs description. Bit positions come
from the signal's `bits` table (`vehicle_derived.SIGNALS["data_quality_mask"]["bits"]`), the
poll periods and stale limits from the generated tester table (`vehicle_cl250.DIDS` and
`DID_STALE_AFTER_MS`), the stall threshold from `const.data_quality_tester_stall_gap_ms`;
none is written here.

Unlike every other signal a stale DID does not invalidate this one: it is what the mask
reports, so the DID states are read through Env.tester (a TesterTable) instead of value
feeds. The mask is therefore always a number on its grid.

A DID counts as bad at sample time t when its newest stored record (by block time) is
  - absent (no record yet) or state neverReceived,
  - state negativeResponse (the NRC of its last request),
  - state valid or stale whose age, aged to t (age_ms + t - record time), exceeds its
    stale_after_ms (a stored "valid" record goes stale between two records).
State skipped never counts. D-068 "stopped" DIDs: the stop is a tester-internal condition and
the wire block has no state for it; its own doc says a stopped DID is shown as
negativeResponse (raw 0x31) or skipped, so a record-only consumer (this one) takes a DID as
stopped when it is unverified in the generated vehicle table (`verified: false`) AND its
current record is negativeResponse with NRC 0x31 (requestOutOfRange) AND it had no positive
(valid/stale) record earlier in the session (D-068 item 2, D-104). Such a DID and every
skipped one never count. A verified DID with NRC 0x31, or an unverified one that answered
positively before, still counts.

The generated Python table has no `verified` column, so it is read from the generated C
table of the same pinned defs (gen/c/conn/vehicle_cl250.c, the table conn and rt-core use).
"""

from __future__ import annotations

import functools
import re

from vehicle_server.decode import vsig_state
from vehicle_server.defs import _DEFS_ROOT, uds, vehicle_cl250, vehicle_derived
from vehicle_server.derived.context import Env, Feed
from vehicle_server.derived.formulas import Outcome, _series
from vehicle_server.derived.inputs import DidView, TesterTable

_BUS_OFF_COUNT = "sensor.can_bus_off_count"
_STEP_GAP_MAX = "sensor.tester_step_gap_max"
_STALL_GAP = "const.data_quality_tester_stall_gap_ms"

STATE_NEVER_RECEIVED = vsig_state("neverReceived")
STATE_SKIPPED = vsig_state("skipped")
STATE_NEGATIVE_RESPONSE = vsig_state("negativeResponse")
NRC_REQUEST_OUT_OF_RANGE = uds.NRC_REQUEST_OUT_OF_RANGE  # ISO 14229 0x31, D-068's stop NRC

_C_TABLE = _DEFS_ROOT / "gen" / "c" / "conn" / "vehicle_cl250.c"
_C_ROW = re.compile(r"\{\s*VEHICLE_CL250_DID_\w+,.*,\s*(true|false)\s*\},\s*$")


def _bit_masks() -> dict[str, int]:
    """{bit name: mask value (1 << position)} from the defs `bits` table."""
    bits = vehicle_derived.SIGNALS["data_quality_mask"]["bits"]
    return {name: 1 << position for position, name in bits.items()}


def _poll_groups() -> dict[int, list[tuple[int, int]]]:
    """{poll period ms: [(did, stale_after_ms)]} over the polled DIDs of the tester table."""
    groups: dict[int, list[tuple[int, int]]] = {}
    for name, entry in vehicle_cl250.DIDS.items():
        groups.setdefault(entry[8], []).append((entry[0], vehicle_cl250.DID_STALE_AFTER_MS[name]))
    return groups


@functools.cache
def unverified_dids() -> frozenset[int]:
    """DID numbers with `verified: false` in the generated vehicle table (rows are in the
    table order of vehicle_cl250.DIDS). Raises if the table cannot be matched to DIDS."""
    flags = [
        m.group(1) == "true"
        for line in _C_TABLE.read_text().splitlines()
        if (m := _C_ROW.match(line.strip()))
    ]
    dids = [entry[0] for entry in vehicle_cl250.DIDS.values()]
    if len(flags) != len(dids):
        raise ValueError(f"{_C_TABLE}: {len(flags)} rows, expected {len(dids)}")
    return frozenset(did for did, verified in zip(dids, flags, strict=True) if not verified)


def is_stopped(view: DidView, did: int) -> bool:
    """The record-only reading of a D-068 stopped DID (see the module docstring)."""
    return (
        did in unverified_dids()
        and view.state == STATE_NEGATIVE_RESPONSE
        and view.raw == NRC_REQUEST_OUT_OF_RANGE
        and not view.answered_before
    )


def did_is_bad(table: TesterTable, did: int, stale_after_ms: int, t: int) -> bool:
    """True when `did` counts toward its poll bit at time t (see the module docstring)."""
    view = table.at(did, t)
    if view is None or view.state == STATE_NEVER_RECEIVED:
        return True
    if view.state == STATE_SKIPPED:
        return False
    if view.state == STATE_NEGATIVE_RESPONSE:
        return not is_stopped(view, did)
    return view.age_ms > stale_after_ms  # valid or stale record: judged by its age at t


def poll_bits(table: TesterTable, t: int) -> int:
    """The poll_<N>ms part of the mask at t."""
    masks = _bit_masks()
    value = 0
    for period, dids in _poll_groups().items():
        mask = masks[f"poll_{period}ms"]  # KeyError: a poll period without a defs bit
        if any(did_is_bad(table, did, stale, t) for did, stale in dids):
            value |= mask
    return value


def _latest(feed: Feed, t: int) -> float | None:
    """The feed's value at t, None when stale, missing or invalid (unknown counts as bad)."""
    i = feed.latest(t)
    if i < 0 or t - feed.times[i] > feed.stale_after_ms:
        return None
    return feed.values[i]


@_series("data_quality_mask", needs_tester=True)
def data_quality_mask(env: Env, grid: list[int]) -> list[Outcome]:
    """Sum of the set bits at each grid time (see the module docstring).

    bus_off compares the fresh can_bus_off_count with the previous sample's (0 before the
    first). The previous count is that of the last grid sample where the counter was fresh;
    a stale or missing counter sets the bit and leaves the remembered count unchanged.
    tester_stall: fresh tester_step_gap_max > const.data_quality_tester_stall_gap_ms, a stale
    or missing one sets the bit."""
    table = env.tester
    if table is None:
        raise ValueError("data_quality_mask needs the tester table")
    masks = _bit_masks()
    stall_gap = env.const(_STALL_GAP)
    bus_feed, gap_feed = env.feed(_BUS_OFF_COUNT), env.feed(_STEP_GAP_MAX)
    previous = 0.0
    out: list[Outcome] = []
    for t in grid:
        value = poll_bits(table, t)
        count = _latest(bus_feed, t)
        if count is None:
            value |= masks["bus_off"]
        else:
            if count > previous:
                value |= masks["bus_off"]
            previous = count
        gap = _latest(gap_feed, t)
        if gap is None or gap > stall_gap:
            value |= masks["tester_stall"]
        out.append((float(value), None))
    return out
