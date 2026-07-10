"""
Tool 2 — score_candidate
Applies the weighted rubric to a CandidateProfile and returns a ScoreCard.
Every criterion score MUST have a non-empty evidence_line (FR-4.3).
"""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from recruitment_agent.models import (
    CandidateProfile,
    CriterionScore,
    RubricCriterion,
    ScoreCard,
)

load_dotenv(override=True)

_SYSTEM_PROMPT = """\
You are a structured hiring evaluator.
Score a candidate profile against a rubric. Return ONLY valid JSON — no markdown, no explanation.

RULES:
1. Score each criterion strictly on a 0–5 integer scale using the provided descriptors.
2. Every score MUST include an evidence_line: a direct quote or specific line reference
   from the candidate's profile. If you cannot find evidence, score 0 and state "No evidence found."
3. Do NOT let candidate name, gender, age, or institution prestige influence scores.
4. Score ONLY on the rubric criteria provided.

Output JSON schema (one object per criterion, in the same order as the rubric):
[
  {
    "criterion": "criterion name",
    "score": integer 0-5,
    "evidence_line": "exact quote or line reference from the profile"
  },
  ...
]
"""


def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        openai_api_key=os.getenv("GITHUB_TOKEN"),
        openai_api_base="https://models.inference.ai.azure.com",
        temperature=0,
    )


def score_candidate(
    profile: CandidateProfile,
    rubric: list[RubricCriterion],
) -> ScoreCard:
    """
    Score a candidate profile against the rubric.

    Raises ValueError if any CriterionScore has an empty evidence_line,
    enforcing FR-4.3.
    """
    rubric_text = _format_rubric(rubric)
    profile_text = _format_profile(profile)

    prompt = (
        f"CANDIDATE PROFILE:\n{profile_text}\n\n"
        f"RUBRIC:\n{rubric_text}\n\n"
        "Score each criterion and return the JSON array."
    )

    llm = _get_llm()
    response = llm.invoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    scores_data = json.loads(raw)
    criterion_scores: list[CriterionScore] = []

    for item in scores_data:
        cs = CriterionScore(
            criterion=item["criterion"],
            score=int(item["score"]),
            evidence_line=item.get("evidence_line", "").strip(),
        )
        if not cs.evidence_line:
            raise ValueError(
                f"score_candidate: missing evidence_line for criterion "
                f"'{cs.criterion}' on candidate '{profile.name}'"
            )
        criterion_scores.append(cs)

    weighted_total = _compute_weighted_total(criterion_scores, rubric)

    return ScoreCard(
        candidate_name=profile.name,
        criterion_scores=criterion_scores,
        weighted_total=round(weighted_total, 3),
    )


def _compute_weighted_total(
    scores: list[CriterionScore],
    rubric: list[RubricCriterion],
) -> float:
    """Compute the weighted average score on a 0–5 scale."""
    weight_map = {c.name: c.weight for c in rubric}
    total = 0.0
    for cs in scores:
        weight = weight_map.get(cs.criterion, 0.0)
        total += cs.score * weight
    return total


def _format_rubric(rubric: list[RubricCriterion]) -> str:
    lines = []
    for c in rubric:
        lines.append(f"Criterion: {c.name} (weight: {c.weight:.0%})")
        for level, desc in sorted(c.scale_descriptors.items()):
            lines.append(f"  {level}: {desc}")
        lines.append("")
    return "\n".join(lines)


def _format_profile(profile: CandidateProfile) -> str:
    return (
        f"Name: {profile.name}\n"
        f"Skills: {', '.join(profile.skills) if profile.skills else 'None listed'}\n"
        f"Years of experience: {profile.years_experience}\n"
        f"Education: {profile.education}\n"
        f"Projects:\n"
        + "\n".join(f"  - {p}" for p in profile.projects)
    )
