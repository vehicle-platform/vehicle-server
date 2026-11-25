"""Rider-readable labels and unit formatting, shared by the chat templates and the
notifications (D-121, D-123).

Formatting is a unit conversion of a stored or tool-returned value, never new math: seconds
become "18 dk 36 sn", kilometres keep one decimal, counts are integers. The Turkish decimal
separator is a comma. Every number in a sentence comes from the values passed in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

# kind -> how the value is written: duration (seconds in), km, count, c (degC), v, pct, rpm, num
_SIGNALS: dict[str, tuple[str, str, str]] = {
    "ride_distance": ("Mesafe", "Distance", "km"),
    "ride_time": ("Sürüş süresi", "Ride time", "duration"),
    "ride_idle_time": ("Rölanti süresi", "Idle time", "duration"),
    "ride_stop_count": ("Durma sayısı", "Stops", "count"),
    "ride_warmup_time": ("Isınma süresi", "Warm-up time", "duration"),
    "ride_start_coolant_temp": ("Başlangıç soğutma suyu sıcaklığı", "Start coolant temp", "c"),
    "ride_end_coolant_temp": ("Bitiş soğutma suyu sıcaklığı", "End coolant temp", "c"),
    "ride_coolant_rate_max": ("En hızlı ısınma (°C/dk)", "Max coolant rise (°C/min)", "num"),
    "ride_thermal_cycle_count": ("Isınma/soğuma döngüsü", "Thermal cycles", "count"),
    "ride_cranking_dip": ("Marş sırasındaki en düşük akü gerilimi", "Cranking minimum", "v"),
    "ride_rest_voltage": ("Dinlenme akü gerilimi", "Rest voltage", "v"),
    "ride_shift_count": ("Vites değiştirme", "Gear shifts", "count"),
    "ride_launch_count": ("Kalkış sayısı", "Launches", "count"),
    "ride_over_rev_time": ("Aşırı devirde geçen süre", "Time over-revving", "duration"),
    "ride_aggressiveness_score": ("Sürüş sertliği puanı", "Riding intensity score", "num"),
}

_UNIT_TEXT = {"c": " °C", "v": " V", "pct": " %", "rpm": " rpm"}

# Rider-relevant values of the one-sentence ride summary, in reading order.
SENTENCE_NAMES = ("ride_distance", "ride_time", "ride_stop_count", "ride_idle_time")


def _decimal(text: str, locale: str) -> str:
    return text.replace(".", ",") if locale == "tr" else text


def _number(value: float, decimals: int, locale: str, strip: bool = False) -> str:
    text = f"{value:.{decimals}f}"
    if strip and "." in text:
        text = text.rstrip("0").rstrip(".")
    return _decimal(text, locale)


def format_duration(seconds: float, locale: str = "tr") -> str:
    """Whole seconds as "18 dk 36 sn" ("1 sa 5 dk 3 sn"); zero parts after the first drop."""
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    units = ("sa", "dk", "sn") if locale == "tr" else ("h", "min", "s")
    parts = [(hours, units[0]), (minutes, units[1]), (secs, units[2])]
    while parts and parts[0][0] == 0 and len(parts) > 1:
        parts.pop(0)
    shown = [f"{n} {u}" for n, u in parts if n or len(parts) == 1]
    return " ".join(shown) if shown else f"0 {units[2]}"


def format_km(value: float, locale: str = "tr") -> str:
    return f"{_number(value, 1, locale)} km"


def format_count(value: float) -> str:
    return str(int(round(value)))


def format_value(
    name: str, value: float, unit: str | None, locale: str = "tr", label_has_unit: bool = False
) -> str:
    """One signal value as text: the table decides the kind, else the tool's own unit.

    `label_has_unit`: the label already names the unit ("... (°C/dk)"), so no suffix is added.
    """
    kind = _SIGNALS.get(name, ("", "", "num"))[2]
    if kind == "duration":
        return format_duration(value, locale)
    if kind == "km":
        return format_km(value, locale)
    if kind == "count":
        return format_count(value)
    suffix = "" if label_has_unit else (_UNIT_TEXT.get(kind) or (f" {unit}" if unit else ""))
    if kind in ("c", "v"):
        return _number(value, 1, locale) + suffix
    return _number(value, 2, locale, strip=True) + suffix


def label(name: str, locale: str = "tr") -> str | None:
    entry = _SIGNALS.get(name)
    if entry is None:
        return None
    return entry[0] if locale == "tr" else entry[1]


def _usable(values: Mapping[str, float], name: str) -> float | None:
    value = values.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def ride_sentence(values: Mapping[str, float], locale: str = "tr") -> str | None:
    """The natural-language ride summary, from whichever of the four values exist."""
    distance = _usable(values, "ride_distance")
    duration = _usable(values, "ride_time")
    stops = _usable(values, "ride_stop_count")
    idle = _usable(values, "ride_idle_time")
    tr = locale == "tr"
    sentences: list[str] = []
    if distance is not None and duration is not None:
        d, t = format_km(distance, locale), format_duration(duration, locale)
        sentences.append(f"{d} sürdün, yaklaşık {t}." if tr else f"You rode {d} in about {t}.")
    elif distance is not None:
        d = format_km(distance, locale)
        sentences.append(f"{d} sürdün." if tr else f"You rode {d}.")
    elif duration is not None:
        t = format_duration(duration, locale)
        sentences.append(f"Yaklaşık {t} sürdün." if tr else f"You rode for about {t}.")
    tail: list[str] = []
    if stops is not None:
        n = format_count(stops)
        tail.append(f"{n} kez durdun" if tr else f"You stopped {n} times")
    if idle is not None:
        i = format_duration(idle, locale)
        tail.append(f"rölantide {i} geçti" if tr else f"idled {i}")
    if tail:
        joined = ", ".join(tail) if tr else " and ".join(tail)
        sentences.append(joined[0].upper() + joined[1:] + ".")
    return " ".join(sentences) or None


# Human labels of the inputs a ride summary can lack (data-quality notifications). Unknown
# names fall back to the signal name with underscores replaced.
_INPUT_LABELS = {
    "did.ENGINE_LOAD": "Motor yükü",
    "did.ENGINE_FUEL_RATE": "Yakıt debisi",
    "did.LONG_TERM_FUEL_TRIM_B1": "Uzun vadeli yakıt düzeltmesi",
    "did.ENGINE_OIL_TEMP": "Yağ sıcaklığı",
    "sensor.gps_ground_speed": "GPS hızı",
    "sensor.gps_speed_accuracy": "GPS hız doğruluğu",
    "sensor.gps_fix_type": "GPS konum durumu",
    "sensor.imu_accel_x": "İvmeölçer",
    "sensor.lean_angle": "Yatış açısı",
    "sensor.can_tx_error_count": "CAN hata sayacı",
    "sensor.can_rx_error_count": "CAN hata sayacı",
    "sensor.can_bus_off_count": "CAN hat kesintisi sayacı",
    "sensor.unanswered_did_count": "Cevapsız tanı isteği sayacı",
    "sensor.tester_rtt_max": "Tanı cevap süresi",
    "sensor.tester_rtt_did": "Tanı cevap süresi",
    "sensor.tester_nrc78_count": "Tanı bekleme sayacı",
    "sensor.tester_step_gap_max": "Tanı döngü boşluğu",
    "derived.road_grade": "Yol eğimi",
    "derived.lateral_accel": "Yanal ivme",
    "derived.lugging": "Düşük devirde zorlanma",
    "derived.cold_engine_abuse": "Soğuk motor zorlanması",
    "derived.volumetric_efficiency": "Hacimsel verimlilik",
    "derived.ride_fuel_used": "Yakıt tüketimi",
}


def input_label(name: str) -> str:
    known = _INPUT_LABELS.get(name)
    if known is not None:
        return known
    base = name.split(".", 1)[-1].replace("_", " ").lower()
    return base[:1].upper() + base[1:]
