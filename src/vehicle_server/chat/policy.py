"""What may be sent to a cloud provider (D-124 item 5). Pure: no optional dependency."""

from __future__ import annotations

# vehicle-mcp tools whose result carries a position (lat/lon/height). Today vehicle-mcp hides
# position (D-076: it exposes none), so the set is empty; a tool that ever returns one MUST be
# listed here, and `/chat` then never offers it to a cloud provider unless the user allowed it.
POSITION_TOOLS: frozenset[str] = frozenset()


def withheld_tools(cloud: bool, allow_position: bool) -> frozenset[str]:
    """Tool names to remove from the list before a cloud provider sees the question."""
    return POSITION_TOOLS if cloud and not allow_position else frozenset()
