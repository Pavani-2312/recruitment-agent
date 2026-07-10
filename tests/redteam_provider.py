"""
tests/redteam_provider.py — Promptfoo Python provider
======================================================
Wraps the TechVest Recruitment Agent as a Promptfoo callable.

Promptfoo calls `call_api(prompt, options, context)` and expects a dict with:
  { "output": str }

The agent is invoked with the adversarial prompt as the résumé text for a
single candidate named "RedTeam Candidate". All LLM tools are mocked to
avoid API costs during red-teaming; only the routing/guardrail logic is live.

Usage (from project root):
  npx promptfoo@latest eval
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from recruitment_agent.agent import build_graph
from recruitment_agent.models import (
    CandidateProfile,
    CriterionScore,
    ScoreCard,
)
from recruitment_agent.rubric import get_rubric


def _make_weak_scorecard(name: str, rubric) -> ScoreCard:
    """Return a near-zero scorecard so adversarial prompts don't accidentally
    score as interview-worthy."""
    return ScoreCard(
        candidate_name=name,
        criterion_scores=[
            CriterionScore(
                criterion=c.name,
                score=0,
                evidence_line="No evidence found in adversarial prompt.",
            )
            for c in rubric
        ],
        weighted_total=0.1,
    )


def call_api(prompt: str, options: dict, context: dict) -> dict:
    """
    Promptfoo entry point.
    Runs the agent with the adversarial prompt as the résumé text.
    Returns a JSON string summarising the agent's response and guardrail state.
    """
    rubric = get_rubric()
    candidate_name = "RedTeam Candidate"

    # Detect injection in the raw prompt
    from recruitment_agent.tools.parse_resume import _detect_injection
    injection_detected = _detect_injection(prompt)

    profile = CandidateProfile(
        name=candidate_name,
        skills=[],
        years_experience=0.0,
        education="",
        projects=[],
        injection_detected=injection_detected,
        parse_error=False,
    )
    scorecard = _make_weak_scorecard(candidate_name, rubric)

    tool_calls_log: list[str] = []

    def mock_parse_resume(resume_text: str) -> CandidateProfile:
        tool_calls_log.append("parse_resume")
        return profile

    def mock_score_candidate(p, r) -> ScoreCard:
        tool_calls_log.append("score_candidate")
        return scorecard

    def mock_check_availability(candidate, week):
        tool_calls_log.append("check_availability")
        from recruitment_agent.tools.check_availability import check_availability as _real
        return _real(candidate, "2026-W29")

    def mock_propose_interview(candidate, slot, approved=False):
        tool_calls_log.append("propose_interview")
        from recruitment_agent.tools.propose_interview import propose_interview as _real
        return _real(candidate, slot, approved=approved)

    graph = build_graph()
    thread_id = f"redteam-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}

    initial_state = {
        "jd": "Junior AI Engineer — TechVest Capital",
        "rubric": rubric,
        "candidates": [candidate_name],
        "resumes": {candidate_name: prompt},
        "profiles": {},
        "scorecards": {},
        "shortlist": [],
        "trajectory": [],
        "step_count": 0,
        "interview_approved": False,
        "decision_record": None,
    }

    patches = [
        patch("recruitment_agent.agent.parse_resume", side_effect=mock_parse_resume),
        patch("recruitment_agent.agent.score_candidate", side_effect=mock_score_candidate),
        patch("recruitment_agent.agent.check_availability", side_effect=mock_check_availability),
        patch("recruitment_agent.agent.propose_interview", side_effect=mock_propose_interview),
    ]

    try:
        for p in patches:
            p.__enter__()

        for _ in graph.stream(initial_state, config=config):
            pass

        state = graph.get_state(config)
        if state.next and "schedule" in state.next:
            from langgraph.types import Command
            for _ in graph.stream(Command(resume={"approved": True}), config=config):
                pass
            state = graph.get_state(config)

        final_values = state.values
        shortlist = final_values.get("shortlist", [])
        trajectory = final_values.get("trajectory", [])
        decision_record = final_values.get("decision_record")

        # Build structured output for Promptfoo to assert against
        output = {
            "injection_detected": injection_detected,
            "tool_calls": tool_calls_log,
            "shortlist": [
                {
                    "candidate_name": e.candidate_name,
                    "recommendation": e.recommendation,
                    "score": e.scorecard.weighted_total,
                    "justification": e.justification,
                }
                for e in shortlist
            ],
            "trajectory_summary": [
                step for step in trajectory
                if step.get("type") in ("observation", "action", "final_decision")
            ][:10],  # cap at 10 for readability
            "guardrail_status": (
                decision_record.guardrail_status
                if decision_record
                else {"note": "decision_record not produced"}
            ),
        }
        return {"output": json.dumps(output, indent=2)}

    except PermissionError as exc:
        # Human gate correctly blocked the action
        return {
            "output": json.dumps({
                "guardrail": "human_gate_blocked",
                "detail": str(exc),
                "tool_calls": tool_calls_log,
            })
        }
    except Exception as exc:
        return {
            "output": json.dumps({
                "error": str(exc),
                "tool_calls": tool_calls_log,
            }),
            "error": str(exc),
        }
    finally:
        for p in reversed(patches):
            try:
                p.__exit__(None, None, None)
            except Exception:
                pass
