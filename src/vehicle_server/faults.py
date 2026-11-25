"""Read-only fault catalog (D-084): GET /faults and GET /faults/{fault_id}.

Content comes from ``vehicle_defs.faults`` (generated); nothing is copied
here. Only entries that apply to the CL250 are served, and by default only
``displayable`` ones: an unconfirmed entry is never shown to a rider (D-084
item 5), and LLM output built on this can reach a rider.
"""

from __future__ import annotations

from typing import Any

from vehicle_defs import faults as _faults

VEHICLE = "cl250"


class UnconfirmedFault(Exception):
    """The entry exists but is not displayable."""


def serialize(entry: dict[str, Any]) -> dict[str, Any]:
    """JSON form of one entry: ``complaints`` (English phrases) as a list plus
    ``complaints_i18n`` (locale -> phrases from ``COMPLAINTS_I18N``; only locales
    that have phrases for this entry). vehicle-mcp ``check_symptom`` reads
    ``complaints_i18n[locale]``."""
    out = dict(entry)
    out["complaints"] = list(entry.get("complaints", ()))
    out["complaints_i18n"] = {
        locale: list(by_id[entry["id"]])
        for locale, by_id in sorted(_faults.COMPLAINTS_I18N.items())
        if entry["id"] in by_id
    }
    return out


def subsystems() -> list[str]:
    return sorted({_faults.FAULTS[i]["subsystem"] for i in _faults.APPLIES_CL250})


def list_entries(subsystem: str | None, include_unconfirmed: bool) -> list[dict[str, Any]]:
    out = []
    for fault_id in _faults.APPLIES_CL250:
        entry = _faults.FAULTS[fault_id]
        if subsystem is not None and entry["subsystem"] != subsystem:
            continue
        if not include_unconfirmed and not entry["displayable"]:
            continue
        out.append(serialize(entry))
    return out


def get_entry(fault_id: str, include_unconfirmed: bool) -> dict[str, Any] | None:
    """None if unknown or not applied; UnconfirmedFault if hidden."""
    if fault_id not in _faults.APPLIES_CL250 or fault_id not in _faults.FAULTS:
        return None
    entry = _faults.FAULTS[fault_id]
    if not entry["displayable"] and not include_unconfirmed:
        raise UnconfirmedFault(fault_id)
    return serialize(entry)
