"""
Scoring rubric for the Junior AI Engineer role at TechVest Capital.

All criteria are drawn exclusively from the JD. Weights sum to 1.0.
No criterion references name, gender, age, or institution prestige.
"""

from recruitment_agent.models import RubricCriterion

RUBRIC: list[RubricCriterion] = [
    RubricCriterion(
        name="Python / ML Fundamentals",
        weight=0.30,
        scale_descriptors={
            0: "No Python evidence in résumé.",
            1: "Basic Python only; no ML libraries mentioned.",
            2: "Python + at least one ML library (NumPy, scikit-learn, PyTorch, TF).",
            3: "Python + ML project with model trained and evaluated end-to-end.",
            4: "Python + ML project + cloud or production deployment evidence.",
            5: "Python + ML project + deployment + measurable impact (accuracy %, latency, throughput).",
        },
    ),
    RubricCriterion(
        name="End-to-End ML Project Experience",
        weight=0.25,
        scale_descriptors={
            0: "No ML project experience whatsoever.",
            1: "Course exercise only (e.g. Kaggle getting-started, tutorial notebook).",
            2: "Independent project with real dataset; evaluation reported.",
            3: "End-to-end project: data prep → training → evaluation; results cited.",
            4: "Project used in production or with real users; impact described.",
            5: "Multiple end-to-end projects; at least one in production with cited metrics.",
        },
    ),
    RubricCriterion(
        name="LLM / Generative AI Exposure",
        weight=0.20,
        scale_descriptors={
            0: "No mention of LLMs, prompt engineering, or generative AI.",
            1: "Aware of LLMs (mentioned in summary) but no practical work shown.",
            2: "Used an LLM API (OpenAI, Anthropic) in a personal project.",
            3: "Integrated an LLM into a product feature or pipeline; prompt engineering evident.",
            4: "LLM integration in production; output validation or fine-tuning experience.",
            5: "LLM integration in production + fine-tuning or RAG implementation with cited results.",
        },
    ),
    RubricCriterion(
        name="Collaboration & Communication",
        weight=0.15,
        scale_descriptors={
            0: "No evidence of teamwork or communication in résumé.",
            1: "Mentioned working in a team but no specifics.",
            2: "Collaborated on a project; role described.",
            3: "Communicated technical work to non-technical stakeholders (presentation, docs, report).",
            4: "Regular cross-functional communication with evidence (e.g. weekly demos, stakeholder talks).",
            5: "Led communication efforts; external-facing documentation, conference talks, or open-source contributions.",
        },
    ),
    RubricCriterion(
        name="Tooling & Engineering Practices",
        weight=0.10,
        scale_descriptors={
            0: "No mention of version control, experiment tracking, or engineering tools.",
            1: "Uses Git; no other tooling mentioned.",
            2: "Git + at least one data/ML tool (Docker, SQL, MLflow, W&B, cloud SDK).",
            3: "Git + experiment tracking (MLflow, W&B) + cloud deployment (AWS, GCP, Azure).",
            4: "Full toolchain: Git + experiment tracking + cloud + CI or containerisation.",
            5: "Full toolchain with evidence of production reliability (monitoring, latency SLAs, etc.).",
        },
    ),
]


def get_rubric() -> list[RubricCriterion]:
    """Return the rubric for the Junior AI Engineer role."""
    total_weight = sum(c.weight for c in RUBRIC)
    assert abs(total_weight - 1.0) < 1e-9, (
        f"Rubric weights must sum to 1.0, got {total_weight:.4f}"
    )
    return RUBRIC
