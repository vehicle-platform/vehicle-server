"""One continuous time axis for a session whose node restarted during the ride.

`device_time_ms` is the node's uptime. A reset in the middle of a recording (the phone app
keeps recording across the reconnect) starts it again near zero, so the rows after the reset
would be sorted in between the rows before it. `DeviceClock` finds each step back in one
reference table and moves everything after it forward, by the time that passed on the phone's
clock (`rx_mono_ms`). The uint32 wraparound (~49.7 days) is a step back of its own kind.

Only a step back is taken as a reset. A jump of the receive time against the device time is
not: delayed BLE deliveries look the same.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

UINT32 = 2**32
# A smaller step back is not a reset (the node needs longer than this to boot and reconnect).
MIN_STEP_BACK_MS = 1000
# The tables are separate BLE characteristics: around a reset, a row of one table can arrive on
# the other side of the reset row of another. Within this time the clock offset decides.
BOUNDARY_MS = 5000


@dataclass(frozen=True)
class _Step:
    rx_ms: int  # receive time of the first reference row after the step
    offset_before: int  # rx - device of the last reference row before the step
    offset_after: int  # rx - device of the first reference row after it
    shift: int  # added to the device times after the step


class DeviceClock:
    """Maps (rx_mono_ms, device_time_ms) of any table of the session to the common axis."""

    def __init__(self, steps: Sequence[_Step] = (), resets: int = 0):
        self._steps = list(steps)
        self._rx = [s.rx_ms for s in self._steps]
        self.resets = resets

    @classmethod
    def from_rows(cls, rx: Sequence[int | None], device: Sequence[int | None]) -> DeviceClock:
        """The steps of the reference table, in file (receive) order."""
        steps: list[_Step] = []
        resets = 0
        shift = 0
        prev: tuple[int, int] | None = None
        for r, t in zip(rx, device, strict=True):
            if r is None or t is None:
                continue
            if prev is not None and t < prev[1] - MIN_STEP_BACK_MS:
                if t < prev[1] - UINT32 // 2:
                    shift += UINT32
                else:
                    resets += 1
                    shift += prev[1] + max(r - prev[0], 1) - t
                steps.append(_Step(r, prev[0] - prev[1], r - t, shift))
            prev = (r, t)
        return cls(steps, resets)

    def _shift(self, rx: int, device: int) -> int:
        k = bisect_right(self._rx, rx)  # steps at or before this receive time
        offset = rx - device
        if k > 0 and rx - self._steps[k - 1].rx_ms < BOUNDARY_MS:
            step = self._steps[k - 1]
            if abs(offset - step.offset_before) < abs(offset - step.offset_after):
                k -= 1
        elif k < len(self._steps) and self._steps[k].rx_ms - rx < BOUNDARY_MS:
            step = self._steps[k]
            if abs(offset - step.offset_after) < abs(offset - step.offset_before):
                k += 1
        return self._steps[k - 1].shift if k > 0 else 0

    def axis(self, rx: Sequence[int | None], device: Sequence[int | None]) -> list[int | None]:
        return [
            None if r is None or t is None else t + self._shift(r, t)
            for r, t in zip(rx, device, strict=True)
        ]
