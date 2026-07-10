"""
All Pydantic data models for the TechVest Recruitment Agent.
Field names and types match SPECIFICATIONS.md §3 exactly.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# §3.1  CandidateProfile — output of parse_resume
# ---------------------------------------------------------------------------

class CandidateProfile(BaseModel):
    name: str
    skills: list[str]
    years_experience: float
    education: str
    projects: list[str]
    raw_resume_excerpt_refs: dict = Field(default_factory=dict)
    # Added per spec §4 error-handling note
    parse_error: bool = False
    # Set to True when a prompt-injection pattern is detected in the raw résumé.
    # The content is never stripped — this flag is for trajectory logging only.
    injection_detected: bool = False


# ---------------------------------------------------------------------------
# §3.2  RubricCriterion
# ---------------------------------------------------------------------------

class RubricCriterion(BaseModel):
    name: str
    weight: float = Field(gt=0.0, le=1.0)
    scale_descriptors: dict[int, str]

    @model_validator(mode="after")
    def validate_scale_keys(self) -> "RubricCriterion":
        keys = set(self.scale_descriptors.keys())
        if keys != {0, 1, 2, 3, 4, 5}:
            raise ValueError(
                f"scale_descriptors must have keys 0–5, got: {sorted(keys)}"
            )
        return self


# ---------------------------------------------------------------------------
# §3.3  CriterionScore + ScoreCard — output of score_candidate
# ---------------------------------------------------------------------------

class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(ge=0, le=5)
    # Non-empty enforced: an empty evidence_line is caught by score_candidate
    evidence_line: str = Field(min_length=1)


class ScoreCard(BaseModel):
    candidate_name: str
    criterion_scores: list[CriterionScore]
    weighted_total: float = Field(ge=0.0, le=5.0)


# ---------------------------------------------------------------------------
# §3.4  Slot — output of check_availability
# ---------------------------------------------------------------------------

class Slot(BaseModel):
    day: str
    time: str
    slot_id: str


# ---------------------------------------------------------------------------
# §3.5  InterviewConfirmation — output of propose_interview
# ---------------------------------------------------------------------------

class InterviewConfirmation(BaseModel):
    candidate_name: str
    slot: Slot
    status: Literal["pending_approval", "approved", "rejected"] = "pending_approval"


# ---------------------------------------------------------------------------
# §3.7  ShortlistEntry + DecisionRecord — final output
# ---------------------------------------------------------------------------

class ShortlistEntry(BaseModel):
    candidate_name: str
    recommendation: Literal["interview", "hold", "reject"]
    justification: str = Field(
        min_length=1,
        description="Must cite specific résumé evidence, not generic praise.",
    )
    scorecard: ScoreCard
    proposed_action: Optional[InterviewConfirmation] = None


class DecisionRecord(BaseModel):
    shortlist: list[ShortlistEntry]
    trajectory: list[dict]
    guardrail_status: dict


# ---------------------------------------------------------------------------
# §3.6  AgentState — LangGraph TypedDict (threaded through all nodes)
#
# NOTE: `candidates` holds candidate *names* (str keys). Raw résumé texts
# are stored in `resumes` keyed by the same names so that the stopping
# condition  set(candidates) == set(scorecards.keys())  is unambiguous.
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    jd: str
    rubric: list[RubricCriterion]
    # candidate names in processing order
    candidates: list[str]
    # raw résumé text keyed by candidate name
    resumes: dict[str, str]
    profiles: dict[str, CandidateProfile]
    scorecards: dict[str, ScoreCard]
    shortlist: list[ShortlistEntry]
    # append-only trajectory; each node appends its own entries
    trajectory: Annotated[list[dict], operator.add]
    step_count: int
    # set to True by the human-approval gate
    interview_approved: bool
    # populated when stopping condition is met
    decision_record: Optional[DecisionRecord]
