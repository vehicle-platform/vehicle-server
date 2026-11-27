"""What may be sent to an LLM provider (D-124 item 5, D-133). Pure: no optional dependency."""

from __future__ import annotations

# vehicle-mcp tools whose result carries a position (lat/lon/height). Today vehicle-mcp hides
# position (D-076: it exposes none), so the set is empty; a tool that ever returns one MUST be
# listed here, and `/chat` then never offers it to a cloud provider unless the user allowed it.
POSITION_TOOLS: frozenset[str] = frozenset()


# vehicle-mcp tools whose answer quotes rider-written text (D-133: a mark note is untrusted).
# The answer is shown to the rider and stored, but a later turn's LLM prompt carries this
# placeholder instead of the answer, so the text never reaches a model.
UNTRUSTED_TEXT_TOOLS: frozenset[str] = frozenset({"get_ride_marks"})
WITHHELD_ANSWER = "(ride marks listed; rider notes are not repeated)"


def withheld_tools(cloud: bool, allow_position: bool) -> frozenset[str]:
    """Tool names to remove from the list before a cloud provider sees the question."""
    return POSITION_TOOLS if cloud and not allow_position else frozenset()
