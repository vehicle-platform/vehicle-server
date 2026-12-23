"""Downsampled time series of a stored session (GET /sessions/{id}/series).

Series names (the same prefixes as vehicle_server.derived.inputs):
    did.<CATALOG_NAME>   a vehicle_catalog DID with at least one sample
    sensor.<name>        a vehicle_derived.SENSORS entry that SessionInputs resolves to a
                         non-empty series (never a GPS position, D-060)
    derived.<signal>     rows of parquet/derived.parquet with valid == true

Units come from the defs (catalog / SENSORS) or from the unit column of derived.parquet.

Time axis: the node's device_time_ms (uint32 wrap removed by SessionInputs). t0 is the
smallest first-sample time over ALL available series of the session, so two calls with
different filters or windows share one axis; t_ms = sample time - t0.

Downsampling is min/max bucketing: the window is cut into equal-count buckets and the
minimum and maximum sample of each bucket are kept in time order. A spike therefore always
survives, which a plain decimation would lose (anomaly work reads these series).

Knowing the names and t0 takes every series, which is slow for a long ride. They are therefore
remembered per session (`SessionSeries`), so a call for named series reads only those.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from vehicle_server.defs import vehicle_catalog, vehicle_derived
from vehicle_server.derived import derived_path
from vehicle_server.derived.inputs import SessionInputs
from vehicle_server.position import is_position_name

DEFAULT_MAX_POINTS = 2000
MIN_MAX_POINTS = 10
MAX_MAX_POINTS = 20000


@dataclass(frozen=True)
class SeriesData:
    """One full-resolution series: absolute device times (ascending) and values."""

    name: str
    kind: str  # "did" | "sensor" | "derived"
    unit: str | None
    times: list[int]
    values: list[float]


def downsample_minmax(
    times: list[int], values: list[float], max_points: int
) -> tuple[list[int], list[float]]:
    """Min/max bucket reduction to at most max_points samples, in time order.

    The input is split into max_points // 2 equal-count buckets (floor, so the output can
    never exceed max_points) and the first minimum and first maximum of each bucket are
    emitted, once if they coincide. At or below max_points the input is returned as is.
    """
    n = len(times)
    if n <= max_points:
        return list(times), list(values)
    buckets = max(max_points // 2, 1)
    keep: list[int] = []
    for b in range(buckets):
        lo, hi = b * n // buckets, (b + 1) * n // buckets
        if lo == hi:
            continue
        chunk = values[lo:hi]
        i_min = lo + chunk.index(min(chunk))
        i_max = lo + chunk.index(max(chunk))
        keep.extend(sorted({i_min, i_max}))
    return [times[i] for i in keep], [values[i] for i in keep]


def window(
    times: list[int], values: list[float], lo: int | None, hi: int | None
) -> tuple[list[int], list[float]]:
    """Samples with lo <= time <= hi (absolute times; None leaves a side open)."""
    start = 0 if lo is None else bisect.bisect_left(times, lo)
    stop = len(times) if hi is None else bisect.bisect_right(times, hi)
    return times[start:stop], values[start:stop]


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linear-interpolation percentile (the numpy default method)."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _stats(values: list[float]) -> dict[str, float]:
    count = len(values)
    mean = math.fsum(values) / count
    ordered = sorted(values)
    return {
        "count": count,
        "mean": mean,
        "std": math.sqrt(math.fsum((value - mean) ** 2 for value in values) / count),
        "min": ordered[0],
        "max": ordered[-1],
        "p05": _percentile(ordered, 0.05),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
    }


def build_stats_response(
    session_id: str,
    all_series: dict[str, SeriesData],
    names: list[str] | None,
    start_ms: int | None,
    end_ms: int | None,
    t0: int | None = None,
) -> dict:
    """Exact statistics over the full-resolution points in the requested window.

    ``start_ms``/``end_ms`` are relative to ``t0_device_ms`` (the same axis as
    ``GET /sessions/{id}/series``). An empty window returns ``count == 0`` and null
    statistics. The standard deviation is the population standard deviation; the
    percentiles use linear interpolation. ``t0`` is needed when ``all_series`` holds only
    some of the session's series.
    """
    t0 = t0_of(all_series) if t0 is None else t0
    lo = None if start_ms is None else t0 + start_ms
    hi = None if end_ms is None else t0 + end_ms
    series: list[dict] = []
    for name in all_series if names is None else names:
        data = all_series[name]
        times, values = window(data.times, data.values, lo, hi)
        if values:
            entry: dict[str, object] = {"name": name, "kind": data.kind, "unit": data.unit}
            entry.update(_stats(values))
            entry["t_first_ms"] = times[0] - t0
            entry["t_last_ms"] = times[-1] - t0
        else:
            entry = {
                "name": name,
                "kind": data.kind,
                "unit": data.unit,
                "count": 0,
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "p05": None,
                "p50": None,
                "p95": None,
                "t_first_ms": None,
                "t_last_ms": None,
            }
        series.append(entry)
    return {
        "session_id": session_id,
        "t0_device_ms": t0,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "series": series,
    }


def _derived_series(session_dir: Path, only: Collection[str] | None = None) -> list[SeriesData]:
    path = derived_path(session_dir)
    wanted = None if only is None else [n[8:] for n in only if n.startswith("derived.")]
    if wanted == [] or not path.is_file():
        return []
    table = pq.read_table(path, columns=["device_time_ms", "signal", "value", "unit", "valid"])
    table = table.filter(
        pc.and_(
            pc.equal(table["valid"], True),
            pc.and_(pc.is_valid(table["value"]), pc.is_valid(table["device_time_ms"])),
        )
    )
    if wanted is not None:
        table = table.filter(pc.is_in(table["signal"], value_set=pa.array(wanted, pa.string())))
    by_signal: dict[str, list[tuple[int, float, str | None]]] = {}
    for t, signal, v, unit in zip(
        table["device_time_ms"].to_pylist(),
        table["signal"].to_pylist(),
        table["value"].to_pylist(),
        table["unit"].to_pylist(),
        strict=True,
    ):
        if signal is not None and math.isfinite(v):
            by_signal.setdefault(signal, []).append((t, float(v), unit))
    out: list[SeriesData] = []
    for signal, rows in sorted(by_signal.items()):
        rows.sort(key=lambda r: r[0])
        unit = next((u for _, _, u in rows if u), None)
        out.append(
            SeriesData(
                f"derived.{signal}",
                "derived",
                unit,
                [r[0] for r in rows],
                [r[1] for r in rows],
            )
        )
    return out


def load_all(session_dir: Path, only: Collection[str] | None = None) -> dict[str, SeriesData]:
    """Every available series of the session, keyed by name (did, sensor, derived order).

    With `only`, just the series of those names are read (an unavailable name is left out)."""
    inputs = SessionInputs(session_dir)
    found: list[SeriesData] = []
    for did_name, entry in vehicle_catalog.SIGNALS.items():
        if only is not None and f"did.{did_name}" not in only:
            continue
        s = inputs.series(f"did.{did_name}")
        if s is not None:
            found.append(SeriesData(f"did.{did_name}", "did", entry.get("unit"), s.times, s.values))
    for sensor_name, entry in vehicle_derived.SENSORS.items():
        if only is not None and f"sensor.{sensor_name}" not in only:
            continue
        s = inputs.series(f"sensor.{sensor_name}")
        if s is not None:
            found.append(
                SeriesData(f"sensor.{sensor_name}", "sensor", entry.get("unit"), s.times, s.values)
            )
    found.extend(_derived_series(session_dir, only))
    return {
        d.name: d
        for d in found
        if d.times and all(math.isfinite(v) for v in d.values) and not is_position_name(d.name)
    }


def t0_of(all_series: dict[str, SeriesData]) -> int:
    """Smallest first-sample time over all available series (0 if there are none)."""
    return min((d.times[0] for d in all_series.values()), default=0)


@dataclass(frozen=True)
class SeriesIndex:
    """What a call needs from the session without reading its samples again."""

    names: frozenset[str]
    t0: int
    listing: list[dict]  # every series at MIN_MAX_POINTS: how vehicle-mcp asks for the names


_INDEX_MAX = 256
_indexes: OrderedDict[Path, tuple[tuple, SeriesIndex]] = OrderedDict()
_indexes_lock = threading.Lock()


def _stored_state(session_dir: Path) -> tuple:
    """Changes whenever a parquet file of the session is written, added or removed."""
    files = sorted((session_dir / "parquet").glob("*.parquet"))
    return tuple((f.name, (st := f.stat()).st_mtime_ns, st.st_size) for f in files)


class SessionSeries:
    """The series of one session: `index` always, the samples on demand."""

    def __init__(self, session_dir: Path):
        self._dir = session_dir
        self._all: dict[str, SeriesData] | None = None
        state = _stored_state(session_dir)
        with _indexes_lock:
            known = _indexes.get(session_dir)
            if known is not None:
                _indexes.move_to_end(session_dir)
        if known is not None and known[0] == state:
            self.index = known[1]
            return
        self._all = load_all(session_dir)
        t0 = t0_of(self._all)
        listing = build_response("", self._all, None, MIN_MAX_POINTS, None, None, t0)["series"]
        self.index = SeriesIndex(frozenset(self._all), t0, listing)
        with _indexes_lock:
            _indexes[session_dir] = (state, self.index)
            while len(_indexes) > _INDEX_MAX:
                _indexes.popitem(last=False)

    def load(self, names: list[str] | None) -> dict[str, SeriesData]:
        """The named series, or all of them for None."""
        if self._all is not None:
            return self._all
        return load_all(self._dir, names)

    def response(
        self,
        session_id: str,
        names: list[str] | None,
        max_points: int,
        from_ms: int | None,
        to_ms: int | None,
    ) -> dict:
        """The answer of GET /sessions/{id}/series; names must already be validated."""
        t0 = self.index.t0
        if names is None and max_points == MIN_MAX_POINTS and from_ms is None and to_ms is None:
            return {
                "session_id": session_id,
                "t0_device_ms": t0,
                "max_points": max_points,
                "series": self.index.listing,
            }
        return build_response(session_id, self.load(names), names, max_points, from_ms, to_ms, t0)


def build_response(
    session_id: str,
    all_series: dict[str, SeriesData],
    names: list[str] | None,
    max_points: int,
    from_ms: int | None,
    to_ms: int | None,
    t0: int | None = None,
) -> dict:
    """The response body; names must already be validated against all_series. `t0` is needed
    when `all_series` holds only some of the session's series."""
    t0 = t0_of(all_series) if t0 is None else t0
    lo = None if from_ms is None else t0 + from_ms
    hi = None if to_ms is None else t0 + to_ms
    selected = list(all_series) if names is None else names
    series: list[dict] = []
    for name in selected:
        data = all_series[name]
        times, values = window(data.times, data.values, lo, hi)
        total = len(times)
        times, values = downsample_minmax(times, values, max_points)
        series.append(
            {
                "name": name,
                "kind": data.kind,
                "unit": data.unit,
                "points_total": total,
                "downsampled": len(times) < total,
                "t_ms": [t - t0 for t in times],
                "v": values,
            }
        )
    return {
        "session_id": session_id,
        "t0_device_ms": t0,
        "max_points": max_points,
        "series": series,
    }
