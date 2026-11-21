"""The one position-name rule of the server (D-076, invariant 7).

The rule lives in vehicle-defs (``privacy/position_rule.yaml``, generated
``vehicle_defs.position``, T22); this module only re-exports it so the read API, the stats
endpoint and the MDF4 export keep one import and cannot drift apart.
"""

from __future__ import annotations

from vehicle_server.defs import position as _rule

is_position_name = _rule.is_position_name

__all__ = ["is_position_name"]
