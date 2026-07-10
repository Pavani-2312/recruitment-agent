# TechVest Recruitment Agent

An autonomous, multi-tool hiring agent built with **LangGraph** + **GPT-4o Mini** (via OpenRouter). Takes one job description and three candidate résumés, plans its own tool-call sequence, scores every applicant against a weighted rubric, and returns an auditable ranked shortlist.

## Architecture

```
Plan → Act → Observe → Repeat → Gate (human approval before any write action)
```

**Nodes:** `parse` → `score` → `decide` → `schedule` (conditional, shortlisted only)  
**Guardrails:** human-in-the-loop gate · step cap · prompt-injection defence · fairness check · audit log

## Project Structure

```
recruitment-agent/
├── src/recruitment_agent/
│   ├── models.py          # All Pydantic schemas (AgentState, tools I/O, decision)
│   ├── tools/
│   │   ├── parse_resume.py
│   │   ├── score_candidate.py
│   │   ├── check_availability.py
│   │   └── propose_interview.py
│   ├── agent.py           # LangGraph graph definition and compilation
│   ├── rubric.py          # Scoring rubric definition
│   └── data/              # JD and candidate résumés
│       ├── jd.txt
│       ├── priya.txt
│       ├── rahul.txt
│       └── meera.txt
├── tests/
│   ├── test_tools.py      # T-1: tool isolation tests
│   ├── test_injection.py  # T-3: prompt-injection defence
│   └── test_fairness.py   # T-4: fairness check
├── app.py                 # Streamlit UI
├── .env.example
└── pyproject.toml
```

## Setup

```bash
# 1. Copy and fill in your API key
cp .env.example .env

# 2. Install dependencies
uv sync --extra dev

# 3. Run tests
uv run pytest

# 4. Launch the UI
uv run streamlit run app.py
```

## Running the agent directly

```bash
uv run python -m recruitment_agent.agent
```

## Guardrails

| Guardrail | Mechanism |
|---|---|
| Human-in-the-loop | `langgraph.types.interrupt` before `schedule` node |
| Step cap | `recursion_limit` at compile time + `step_count` in state |
| Prompt-injection defence | Résumé wrapped in `<resume_data>` delimiter tags |
| Fairness check | Rubric criteria restricted to JD-relevant skills only |
| Audit log | `DecisionRecord` persisted to `audit_log.json` after each run |
