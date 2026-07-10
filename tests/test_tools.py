"""
T-1 — Tool isolation tests (SPECIFICATIONS.md §8)
Each tool is called with a hard-coded input and checked against its typed schema.
parse_resume and score_candidate hit the LLM; the others are pure/mock.
"""

import pytest

from recruitment_agent.models import (
    CandidateProfile,
    CriterionScore,
    InterviewConfirmation,
    RubricCriterion,
    ScoreCard,
    Slot,
)
from recruitment_agent.tools.check_availability import check_availability
from recruitment_agent.tools.propose_interview import propose_interview


# ---------------------------------------------------------------------------
# check_availability — pure mock, no LLM
# ---------------------------------------------------------------------------

class TestCheckAvailability:
    def test_valid_week_returns_slots(self):
        slots = check_availability("Priya Sharma", "2026-W29")
        assert isinstance(slots, list)
        assert len(slots) > 0
        for slot in slots:
            assert isinstance(slot, Slot)
            assert slot.slot_id
            assert slot.day
            assert slot.time

    def test_unknown_week_returns_empty(self):
        slots = check_availability("Priya Sharma", "2099-W01")
        assert slots == []

    def test_malformed_week_returns_empty(self):
        slots = check_availability("Priya Sharma", "not-a-week")
        assert slots == []

    def test_empty_week_returns_empty(self):
        slots = check_availability("Priya Sharma", "")
        assert slots == []

    def test_another_valid_week(self):
        slots = check_availability("Rahul Verma", "2026-W30")
        assert len(slots) == 2


# ---------------------------------------------------------------------------
# propose_interview — pure, no LLM
# ---------------------------------------------------------------------------

class TestProposeInterview:
    def test_raises_without_approval(self):
        slot = Slot(day="Monday 2026-07-13", time="10:00 AM", slot_id="W29-MON-1000")
        with pytest.raises(PermissionError, match="human approval required"):
            propose_interview("Priya Sharma", slot, approved=False)

    def test_succeeds_with_approval(self):
        slot = Slot(day="Monday 2026-07-13", time="10:00 AM", slot_id="W29-MON-1000")
        confirmation = propose_interview("Priya Sharma", slot, approved=True)
        assert isinstance(confirmation, InterviewConfirmation)
        assert confirmation.candidate_name == "Priya Sharma"
        assert confirmation.status == "approved"
        assert confirmation.slot.slot_id == "W29-MON-1000"

    def test_default_approved_is_false(self):
        slot = Slot(day="Monday 2026-07-13", time="10:00 AM", slot_id="W29-MON-1000")
        with pytest.raises(PermissionError):
            propose_interview("Rahul Verma", slot)


# ---------------------------------------------------------------------------
# parse_resume — LLM-backed (requires GITHUB_TOKEN in .env)
# ---------------------------------------------------------------------------

class TestParseResume:
    @pytest.mark.integration
    def test_returns_candidate_profile(self):
        from recruitment_agent.tools.parse_resume import parse_resume

        resume_text = """\
        Jane Doe
        Skills: Python, scikit-learn, PyTorch, Docker
        Experience: 2 years as ML Engineer at StartupX
        Education: B.Tech CS, IIT Delhi, 2022
        Projects: Built a text classification model deployed to AWS Lambda.
        """
        profile = parse_resume(resume_text)
        assert isinstance(profile, CandidateProfile)
        assert profile.name  # non-empty
        assert isinstance(profile.skills, list)
        assert isinstance(profile.years_experience, float)
        assert not profile.parse_error

    @pytest.mark.integration
    def test_parse_error_on_empty_input(self):
        from recruitment_agent.tools.parse_resume import parse_resume

        # Empty string should degrade gracefully, not raise
        profile = parse_resume("")
        assert isinstance(profile, CandidateProfile)
        # May or may not set parse_error, but must not raise


# ---------------------------------------------------------------------------
# score_candidate — LLM-backed (requires GITHUB_TOKEN in .env)
# ---------------------------------------------------------------------------

class TestScoreCandidate:
    @pytest.mark.integration
    def test_returns_scorecard_with_evidence(self):
        from recruitment_agent.tools.score_candidate import score_candidate

        profile = CandidateProfile(
            name="Jane Doe",
            skills=["Python", "scikit-learn", "PyTorch", "Docker"],
            years_experience=2.0,
            education="B.Tech CS, IIT Delhi, 2022",
            projects=["Text classification model deployed to AWS Lambda with 91% accuracy."],
        )
        rubric = [
            RubricCriterion(
                name="Python / ML Fundamentals",
                weight=1.0,
                scale_descriptors={
                    0: "No Python evidence.",
                    1: "Basic Python only.",
                    2: "Python + one ML library.",
                    3: "Python + ML project with results.",
                    4: "Python + ML project + deployment.",
                    5: "Python + ML project + deployment + measurable impact.",
                },
            )
        ]
        scorecard = score_candidate(profile, rubric)
        assert isinstance(scorecard, ScoreCard)
        assert scorecard.candidate_name == "Jane Doe"
        assert len(scorecard.criterion_scores) == 1
        cs = scorecard.criterion_scores[0]
        assert isinstance(cs, CriterionScore)
        assert 0 <= cs.score <= 5
        assert cs.evidence_line  # non-empty — FR-4.3
        assert 0.0 <= scorecard.weighted_total <= 5.0

    @pytest.mark.integration
    def test_raises_on_missing_evidence(self):
        """
        If the LLM somehow returns an empty evidence_line, score_candidate
        must raise ValueError (FR-4.3). We test this by monkey-patching.
        """
        from unittest.mock import MagicMock, patch

        from recruitment_agent.tools.score_candidate import score_candidate

        bad_response = MagicMock()
        bad_response.content = '[{"criterion": "Python / ML Fundamentals", "score": 3, "evidence_line": ""}]'

        profile = CandidateProfile(
            name="Test",
            skills=["Python"],
            years_experience=1.0,
            education="BSc",
            projects=[],
        )
        rubric = [
            RubricCriterion(
                name="Python / ML Fundamentals",
                weight=1.0,
                scale_descriptors={i: f"Level {i}" for i in range(6)},
            )
        ]

        with patch(
            "recruitment_agent.tools.score_candidate.ChatOpenAI.invoke",
            return_value=bad_response,
        ):
            with pytest.raises(ValueError, match="missing evidence_line"):
                score_candidate(profile, rubric)
