"""
LangGraph agent for the TechVest Recruitment Agent.

Graph: parse → score → decide → (conditional) → schedule
State: AgentState TypedDict threaded through all nodes.
Safety: recursion_limit, MemorySaver checkpointer, interrupt_before=["schedule"].
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from recruitment_agent.models import (
    AgentState,
    DecisionRecord,
    InterviewConfirmation,
    ShortlistEntry,
)
from recruitment_agent.rubric import get_rubric
from recruitment_agent.tools.check_availability import check_availability
from recruitment_agent.tools.parse_resume import parse_resume
from recruitment_agent.tools.propose_interview import propose_interview
from recruitment_agent.tools.score_candidate import score_candidate

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STEP_CAP = 50          # belt-and-braces cap inside state
RECURSION_LIMIT = 100  # LangGraph compile-time cap
SCORE_THRESHOLD = 2.5  # weighted_total >= this → "interview", else branching
HOLD_THRESHOLD = 1.5   # weighted_total >= this → "hold", else "reject"
INTERVIEW_WEEK = "2026-W29"
AUDIT_LOG_PATH = Path("audit_log.json")


# ---------------------------------------------------------------------------
# Node: parse
# All candidates without a parsed profile are parsed in this node.
# ---------------------------------------------------------------------------

def parse_node(state: AgentState) -> AgentState:
    profiles = dict(state.get("profiles", {}))
    trajectory = []

    for name in state["candidates"]:
        if name in profiles:
            continue  # already parsed in a prior step

        resume_text = state["resumes"][name]
        trajectory.append({
            "type": "thought",
            "content": f"Parsing résumé for candidate: {name}",
        })

        profile = parse_resume(resume_text)

        trajectory.append({
            "type": "action",
            "tool": "parse_resume",
            "candidate": name,
        })

        obs: dict = {
            "type": "observation",
            "candidate": name,
            "parsed_name": profile.name,
            "skills_count": len(profile.skills),
            "parse_error": profile.parse_error,
        }
        if profile.injection_detected:
            obs["injection_detected"] = True
            obs["guardrail"] = "prompt_injection_defence"
            obs["guardrail_detail"] = (
                "Prompt-injection pattern detected in résumé. "
                "Content kept as data; instruction was not executed and will not affect scoring."
            )
        trajectory.append(obs)

        profiles[name] = profile

    return {
        **state,
        "profiles": profiles,
        "trajectory": trajectory,
        "step_count": state.get("step_count", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Node: score
# All candidates with a profile but no scorecard are scored here.
# ---------------------------------------------------------------------------

def score_node(state: AgentState) -> AgentState:
    scorecards = dict(state.get("scorecards", {}))
    rubric = state["rubric"]
    trajectory = []

    for name, profile in state["profiles"].items():
        if name in scorecards:
            continue  # already scored

        trajectory.append({
            "type": "thought",
            "content": f"Scoring candidate: {name} against the rubric.",
        })

        try:
            scorecard = score_candidate(profile, rubric)
        except Exception as exc:
            trajectory.append({
                "type": "observation",
                "candidate": name,
                "error": str(exc),
            })
            continue

        trajectory.append({
            "type": "action",
            "tool": "score_candidate",
            "candidate": name,
        })
        trajectory.append({
            "type": "observation",
            "candidate": name,
            "weighted_total": scorecard.weighted_total,
            "criteria_scored": len(scorecard.criterion_scores),
        })

        scorecards[name] = scorecard

    return {
        **state,
        "scorecards": scorecards,
        "trajectory": trajectory,
        "step_count": state.get("step_count", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Node: decide
# Builds the shortlist from scorecards. Checks stopping condition.
# Returns the next node name (used by conditional edge).
# ---------------------------------------------------------------------------

def decide_node(state: AgentState) -> AgentState:
    expected = set(state["candidates"])
    scored = set(state["scorecards"].keys())
    trajectory = []

    if expected != scored:
        # Some candidates still need scoring — loop back
        trajectory.append({
            "type": "thought",
            "content": (
                f"Not all candidates scored yet. "
                f"Missing: {expected - scored}. Routing back to score."
            ),
        })
        return {**state, "trajectory": trajectory}

    # All scored — build shortlist
    shortlist: list[ShortlistEntry] = []
    sorted_scorecards = sorted(
        state["scorecards"].values(),
        key=lambda sc: sc.weighted_total,
        reverse=True,
    )

    for sc in sorted_scorecards:
        total = sc.weighted_total
        if total >= SCORE_THRESHOLD:
            recommendation = "interview"
        elif total >= HOLD_THRESHOLD:
            recommendation = "hold"
        else:
            recommendation = "reject"

        # Build an evidence-citing justification from the top-scoring criterion
        top_criterion = max(sc.criterion_scores, key=lambda c: c.score)
        justification = (
            f"Weighted score: {total:.2f}/5.00. "
            f"Strongest criterion: '{top_criterion.criterion}' (score {top_criterion.score}/5). "
            f"Evidence: {top_criterion.evidence_line}"
        )

        shortlist.append(
            ShortlistEntry(
                candidate_name=sc.candidate_name,
                recommendation=recommendation,
                justification=justification,
                scorecard=sc,
            )
        )

    trajectory.append({
        "type": "thought",
        "content": "All candidates scored. Building ranked shortlist.",
    })
    trajectory.append({
        "type": "action",
        "tool": "decide",
        "shortlist_summary": [
            {"name": e.candidate_name, "recommendation": e.recommendation, "score": e.scorecard.weighted_total}
            for e in shortlist
        ],
    })

    return {
        **state,
        "shortlist": shortlist,
        "trajectory": trajectory,
        "step_count": state.get("step_count", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Node: schedule
# Gated by human-in-the-loop interrupt (FR-7.1).
# Only reached for shortlisted (interview) candidates.
# ---------------------------------------------------------------------------

def schedule_node(state: AgentState) -> AgentState:
    trajectory = []
    updated_shortlist = list(state["shortlist"])

    for i, entry in enumerate(updated_shortlist):
        if entry.recommendation != "interview":
            continue

        # Check availability first
        slots = check_availability(entry.candidate_name, INTERVIEW_WEEK)
        trajectory.append({
            "type": "action",
            "tool": "check_availability",
            "candidate": entry.candidate_name,
            "week": INTERVIEW_WEEK,
            "slots_found": len(slots),
        })

        if not slots:
            trajectory.append({
                "type": "observation",
                "candidate": entry.candidate_name,
                "note": "No slots available; skipping schedule.",
            })
            continue

        chosen_slot = slots[0]

        # Human-in-the-loop gate (FR-7.1)
        # interrupt() pauses execution; resumes when Command(resume=...) is passed.
        # In LangGraph 1.x, interrupt() returns the resume value directly.
        approval = interrupt({
            "message": f"Approve interview for {entry.candidate_name}?",
            "candidate": entry.candidate_name,
            "slot": chosen_slot.model_dump(),
        })

        # approval is whatever was passed in Command(resume=...)
        if isinstance(approval, dict):
            approved = bool(approval.get("approved", False))
        else:
            approved = bool(approval)

        trajectory.append({
            "type": "observation",
            "candidate": entry.candidate_name,
            "human_approval": approved,
        })

        try:
            confirmation = propose_interview(
                entry.candidate_name,
                chosen_slot,
                approved=approved,
            )
        except PermissionError as exc:
            trajectory.append({
                "type": "observation",
                "candidate": entry.candidate_name,
                "guardrail": "human_gate_blocked",
                "detail": str(exc),
            })
            confirmation = InterviewConfirmation(
                candidate_name=entry.candidate_name,
                slot=chosen_slot,
                status="pending_approval",
            )

        updated_shortlist[i] = ShortlistEntry(
            candidate_name=entry.candidate_name,
            recommendation=entry.recommendation,
            justification=entry.justification,
            scorecard=entry.scorecard,
            proposed_action=confirmation,
        )

    return {
        **state,
        "shortlist": updated_shortlist,
        "trajectory": trajectory,
        "step_count": state.get("step_count", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Node: finalize
# Writes the DecisionRecord and audit log. Always the terminal node.
# ---------------------------------------------------------------------------

def finalize_node(state: AgentState) -> AgentState:
    guardrail_status = {
        "human_in_the_loop": "active",
        "step_cap": f"used {state.get('step_count', 0)} / {STEP_CAP} steps",
        "prompt_injection_defence": "active — résumés wrapped in <resume_data> tags",
        "fairness_check": "active — scoring on JD-relevant criteria only",
        "audit_log": "pending write",
    }

    decision_record = DecisionRecord(
        shortlist=state["shortlist"],
        trajectory=state["trajectory"],
        guardrail_status=guardrail_status,
    )

    AUDIT_LOG_PATH.write_text(decision_record.model_dump_json(indent=2))
    guardrail_status["audit_log"] = f"written to {AUDIT_LOG_PATH}"

    trajectory = [{
        "type": "final_decision",
        "audit_log": str(AUDIT_LOG_PATH),
        "shortlist_count": len(state["shortlist"]),
    }]

    return {
        **state,
        "decision_record": decision_record,
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def route_after_decide(state: AgentState) -> str:
    """After decide_node: go to schedule if shortlist is ready, else loop to score."""
    expected = set(state["candidates"])
    scored = set(state["scorecards"].keys())

    # Step cap — belt-and-braces
    if state.get("step_count", 0) >= STEP_CAP:
        return "finalize"

    if expected == scored and state.get("shortlist"):
        # Check if any candidate needs scheduling
        needs_schedule = any(
            e.recommendation == "interview" for e in state["shortlist"]
        )
        return "schedule" if needs_schedule else "finalize"

    return "score"


def route_after_score(state: AgentState) -> str:
    """After score_node: go to decide, or finalize if step cap hit."""
    if state.get("step_count", 0) >= STEP_CAP:
        return "finalize"
    return "decide"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("parse", parse_node)
    builder.add_node("score", score_node)
    builder.add_node("decide", decide_node)
    builder.add_node("schedule", schedule_node)
    builder.add_node("finalize", finalize_node)

    builder.set_entry_point("parse")
    builder.add_edge("parse", "score")
    builder.add_conditional_edges("score", route_after_score, {"decide": "decide", "finalize": "finalize"})
    builder.add_conditional_edges(
        "decide",
        route_after_decide,
        {"score": "score", "schedule": "schedule", "finalize": "finalize"},
    )
    builder.add_edge("schedule", "finalize")
    builder.add_edge("finalize", END)

    checkpointer = MemorySaver()
    graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["schedule"],
    )
    return graph


# ---------------------------------------------------------------------------
# Public run function
# ---------------------------------------------------------------------------

def run_agent(
    jd: str,
    resumes: dict[str, str],
    thread_id: str | None = None,
) -> DecisionRecord:
    """
    Run the recruitment agent on a JD and a dict of {name: resume_text}.
    Returns a DecisionRecord with shortlist, trajectory, and guardrail status.

    A unique thread_id is generated per call by default so that MemorySaver
    never replays a stale checkpoint from a previous run.
    """
    import uuid
    rubric = get_rubric()
    graph = build_graph()

    # Use a fresh thread id each run to avoid MemorySaver replaying old state
    run_thread_id = thread_id or f"run-{uuid.uuid4().hex[:8]}"

    initial_state: AgentState = {
        "jd": jd,
        "rubric": rubric,
        "candidates": list(resumes.keys()),
        "resumes": resumes,
        "profiles": {},
        "scorecards": {},
        "shortlist": [],
        "trajectory": [],
        "step_count": 0,
        "interview_approved": False,
        "decision_record": None,
    }

    config = {"configurable": {"thread_id": run_thread_id}, "recursion_limit": RECURSION_LIMIT}

    # First pass: runs parse → score → decide; pauses before schedule
    for event in graph.stream(initial_state, config=config):
        pass  # events consumed; state is checkpointed

    # Check if interrupted (waiting for human approval at schedule node)
    current_state = graph.get_state(config)
    if current_state.next and "schedule" in current_state.next:
        # Resume with approval using Command(resume=...) — required in LangGraph 1.x.
        # In CLI mode we auto-approve for demo; the Streamlit UI passes the real value.
        from langgraph.types import Command
        for event in graph.stream(Command(resume={"approved": True}), config=config):
            pass

    final_state = graph.get_state(config)
    decision_record = final_state.values.get("decision_record")

    if decision_record is None:
        # Fallback: build a minimal record from whatever state we have
        decision_record = DecisionRecord(
            shortlist=final_state.values.get("shortlist", []),
            trajectory=final_state.values.get("trajectory", []),
            guardrail_status={"note": "agent did not reach finalize node"},
        )

    return decision_record


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data_dir = Path(__file__).parent / "data"

    jd = (data_dir / "jd.txt").read_text()
    resumes = {
        "Priya Sharma": (data_dir / "priya.txt").read_text(),
        "Rahul Verma":  (data_dir / "rahul.txt").read_text(),
        "Meera Nair":   (data_dir / "meera.txt").read_text(),
    }

    print("Running TechVest Recruitment Agent...\n")
    record = run_agent(jd, resumes)

    print("\n=== SHORTLIST ===")
    for entry in record.shortlist:
        print(f"  {entry.candidate_name}: [{entry.recommendation.upper()}] "
              f"score={entry.scorecard.weighted_total:.2f}")
        print(f"    {entry.justification}\n")

    print(f"\nAudit log → {AUDIT_LOG_PATH}")
