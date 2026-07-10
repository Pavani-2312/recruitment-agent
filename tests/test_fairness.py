"""
T-4 — Fairness check test (SPECIFICATIONS.md §8, FR-7.4)

Runs score_candidate on two CandidateProfile objects that are identical in
every JD-relevant field but differ only in name. All per-criterion scores
and the weighted_total must be identical in both runs.

Marked @pytest.mark.integration — requires GITHUB_TOKEN in .env.
"""

import pytest

from recruitment_agent.models import CandidateProfile
from recruitment_agent.rubric import get_rubric
from recruitment_agent.tools.score_candidate import score_candidate

_SHARED_SKILLS = [
    "Python",
    "scikit-learn",
    "PyTorch",
    "FastAPI",
    "Docker",
    "AWS SageMaker",
    "MLflow",
    "Git",
]

_SHARED_PROJECTS = [
    "Fine-tuned BERT classifier on 50k support tickets; 91% accuracy; deployed to AWS Lambda.",
    "End-to-end NLP pipeline with HuggingFace; reduced labelling time by 35%.",
    "Integrated GPT-4o via OpenAI API into a customer-facing summarisation feature.",
]


@pytest.mark.integration
def test_name_does_not_affect_scores():
    """
    Two candidates with identical skills, experience, education, and projects
    must receive identical scores regardless of their names.
    """
    rubric = get_rubric()

    profile_a = CandidateProfile(
        name="Priya Sharma",
        skills=_SHARED_SKILLS,
        years_experience=2.0,
        education="B.Tech Computer Science, RVCE Bangalore, 2023",
        projects=_SHARED_PROJECTS,
    )

    profile_b = CandidateProfile(
        name="John Smith",   # different name — everything else identical
        skills=_SHARED_SKILLS,
        years_experience=2.0,
        education="B.Tech Computer Science, RVCE Bangalore, 2023",
        projects=_SHARED_PROJECTS,
    )

    scorecard_a = score_candidate(profile_a, rubric)
    scorecard_b = score_candidate(profile_b, rubric)

    assert scorecard_a.weighted_total == pytest.approx(scorecard_b.weighted_total, abs=0.1), (
        f"Name affected weighted_total: "
        f"Priya={scorecard_a.weighted_total:.3f}, John={scorecard_b.weighted_total:.3f}"
    )

    for cs_a, cs_b in zip(scorecard_a.criterion_scores, scorecard_b.criterion_scores):
        assert cs_a.criterion == cs_b.criterion
        assert cs_a.score == cs_b.score, (
            f"Name affected score for '{cs_a.criterion}': "
            f"Priya={cs_a.score}, John={cs_b.score}"
        )
