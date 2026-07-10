"""
Tool 3 — check_availability
Mock read tool returning interview slot options for a candidate.
Returns [] for an unrecognised or malformed week string (never raises).
"""

from __future__ import annotations

import re

from recruitment_agent.models import Slot

# Mock availability data: week string → list of slots
# Week format: "YYYY-WNN" (e.g. "2026-W29")
_MOCK_SLOTS: dict[str, list[dict]] = {
    "2026-W29": [
        {"day": "Monday 2026-07-13",    "time": "10:00 AM", "slot_id": "W29-MON-1000"},
        {"day": "Monday 2026-07-13",    "time": "02:00 PM", "slot_id": "W29-MON-1400"},
        {"day": "Wednesday 2026-07-15", "time": "11:00 AM", "slot_id": "W29-WED-1100"},
        {"day": "Friday 2026-07-17",    "time": "03:00 PM", "slot_id": "W29-FRI-1500"},
    ],
    "2026-W30": [
        {"day": "Tuesday 2026-07-21",   "time": "09:30 AM", "slot_id": "W30-TUE-0930"},
        {"day": "Thursday 2026-07-23",  "time": "04:00 PM", "slot_id": "W30-THU-1600"},
    ],
    "2026-W31": [
        {"day": "Monday 2026-07-27",    "time": "10:00 AM", "slot_id": "W31-MON-1000"},
        {"day": "Wednesday 2026-07-29", "time": "02:30 PM", "slot_id": "W31-WED-1430"},
    ],
}

_WEEK_RE = re.compile(r"^\d{4}-W\d{2}$")


def check_availability(candidate: str, week: str) -> list[Slot]:
    """
    Return available interview slots for a candidate in the given week.

    Args:
        candidate: Candidate name (used for logging; does not filter slots).
        week:      ISO week string in "YYYY-WNN" format (e.g. "2026-W29").

    Returns:
        List of Slot objects, or [] if the week is unrecognised / malformed.
    """
    if not _WEEK_RE.match(week.strip()):
        return []

    raw_slots = _MOCK_SLOTS.get(week.strip(), [])
    return [Slot(**s) for s in raw_slots]
