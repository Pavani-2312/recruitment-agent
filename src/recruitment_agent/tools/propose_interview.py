"""
Tool 4 — propose_interview
Action/write tool that proposes an interview slot for a shortlisted candidate.
MUST NOT execute without prior human approval — raises PermissionError otherwise.
This is the only tool in the system that changes the world (FR-4.4).
"""

from __future__ import annotations

from recruitment_agent.models import InterviewConfirmation, Slot


def propose_interview(
    candidate: str,
    slot: Slot,
    approved: bool = False,
) -> InterviewConfirmation:
    """
    Propose an interview for a candidate at a given slot.

    Args:
        candidate: Candidate name.
        slot:      The chosen Slot from check_availability.
        approved:  Must be True (set by the human-in-the-loop gate).
                   If False, raises PermissionError — the tool never fires.

    Returns:
        InterviewConfirmation with status "approved" if approved,
        or "pending_approval" if called without approval (should not
        reach return in that case — PermissionError fires first).

    Raises:
        PermissionError: if called without human approval.
    """
    if not approved:
        raise PermissionError(
            f"propose_interview: human approval required before scheduling "
            f"an interview for '{candidate}'. "
            f"Set approved=True only after receiving explicit human confirmation."
        )

    return InterviewConfirmation(
        candidate_name=candidate,
        slot=slot,
        status="approved",
    )
