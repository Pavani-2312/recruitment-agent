"""
TechVest Recruitment Agent — Streamlit UI

Tab 1 — Shortlist view:
  Sidebar: role summary, rubric, live guardrail status, last-run stats.
  Main: ranked candidate cards with verdict badge, score, evidence-citing
        justification, per-criterion breakdown, and scheduling gate.

Tab 2 — Trajectory & guardrail view:
  Step-by-step thought → action → observation trace, guardrail status panel,
  fairness-check result, and the persisted audit log.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TechVest Recruitment Agent",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "src" / "recruitment_agent" / "data"
AUDIT_LOG = Path("audit_log.json")

VERDICT_COLOURS = {
    "interview": "🟢",
    "hold":      "🟡",
    "reject":    "🔴",
}
VERDICT_LABELS = {
    "interview": "INTERVIEW",
    "hold":      "HOLD",
    "reject":    "NOT A FIT",
}


def _load_data() -> tuple[str, dict[str, str]]:
    jd = (DATA_DIR / "jd.txt").read_text()
    resumes = {
        "Priya Sharma": (DATA_DIR / "priya.txt").read_text(),
        "Rahul Verma":  (DATA_DIR / "rahul.txt").read_text(),
        "Meera Nair":   (DATA_DIR / "meera.txt").read_text(),
    }
    return jd, resumes


def _load_audit_log() -> dict | None:
    if AUDIT_LOG.exists():
        return json.loads(AUDIT_LOG.read_text())
    return None


def _badge(recommendation: str) -> str:
    icon = VERDICT_COLOURS.get(recommendation, "⚪")
    label = VERDICT_LABELS.get(recommendation, recommendation.upper())
    return f"{icon} **{label}**"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar(jd: str, guardrail_status: dict | None = None):
    with st.sidebar:
        st.title("🤖 TechVest Agent")
        st.caption("Junior AI Engineer · LangGraph + GPT-4o Mini")
        st.divider()

        with st.expander("📋 Job Description", expanded=False):
            st.text(jd[:800] + "..." if len(jd) > 800 else jd)

        st.subheader("📊 Scoring Rubric")
        try:
            from recruitment_agent.rubric import get_rubric
            rubric = get_rubric()
            for c in rubric:
                st.markdown(f"**{c.name}** — {c.weight:.0%}")
        except Exception:
            st.warning("Rubric unavailable")

        st.divider()
        st.subheader("🛡️ Guardrails")

        if guardrail_status:
            items = {
                "Step cap":               guardrail_status.get("step_cap", "—"),
                "Human gate":             guardrail_status.get("human_in_the_loop", "—"),
                "Injection defence":      guardrail_status.get("prompt_injection_defence", "—"),
                "Fairness check":         guardrail_status.get("fairness_check", "—"),
                "Audit log":              guardrail_status.get("audit_log", "—"),
            }
            for label, val in items.items():
                if "active" in str(val).lower() or "written" in str(val).lower():
                    st.success(f"✅ {label}")
                elif "pending" in str(val).lower():
                    st.warning(f"⏳ {label}")
                else:
                    st.info(f"ℹ️ {label}: {val}")
        else:
            for label in ["Step cap", "Human gate", "Injection defence", "Fairness check", "Audit log"]:
                st.info(f"⏳ {label} — run agent first")

        st.divider()
        if AUDIT_LOG.exists():
            st.caption(f"📁 Audit log: `{AUDIT_LOG}`")


# ---------------------------------------------------------------------------
# Tab 1 — Shortlist
# ---------------------------------------------------------------------------

def _render_shortlist_tab(record: dict | None, approval_state: dict):
    if record is None:
        st.info("No results yet. Click **Run Agent** to start.")
        return

    shortlist = record.get("shortlist", [])
    if not shortlist:
        st.warning("Agent produced an empty shortlist.")
        return

    st.subheader(f"Ranked Shortlist — {len(shortlist)} candidates")

    for rank, entry in enumerate(shortlist, start=1):
        name = entry["candidate_name"]
        rec = entry["recommendation"]
        score = entry["scorecard"]["weighted_total"]
        justification = entry["justification"]
        criteria = entry["scorecard"]["criterion_scores"]
        proposed = entry.get("proposed_action")

        with st.container(border=True):
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.markdown(f"### {rank}. {name}")
            with col2:
                st.markdown(_badge(rec))
            with col3:
                st.metric("Score", f"{score:.2f} / 5.00")

            st.markdown(f"**Justification:** {justification}")

            with st.expander("Per-criterion scores"):
                for cs in criteria:
                    st.markdown(
                        f"- **{cs['criterion']}**: {cs['score']}/5 — "
                        f"*{cs['evidence_line']}*"
                    )

            # Scheduling gate — only for interview candidates
            if rec == "interview":
                if proposed and proposed.get("status") == "approved":
                    slot = proposed["slot"]
                    st.success(
                        f"✅ Interview scheduled: {slot['day']} at {slot['time']} "
                        f"(slot {slot['slot_id']})"
                    )
                else:
                    st.warning("⏳ Interview pending human approval")
                    if st.button(
                        f"✅ Approve interview for {name}",
                        key=f"approve_{name}",
                    ):
                        approval_state[name] = True
                        st.success(
                            f"Approval recorded for {name}. "
                            "Re-run the agent to confirm scheduling."
                        )


# ---------------------------------------------------------------------------
# Tab 2 — Trajectory & Guardrails
# ---------------------------------------------------------------------------

def _render_trajectory_tab(record: dict | None):
    if record is None:
        st.info("No trajectory yet. Run the agent first.")
        return

    trajectory = record.get("trajectory", [])
    guardrail_status = record.get("guardrail_status", {})

    # Guardrail panel
    st.subheader("🛡️ Guardrail Status")
    cols = st.columns(5)
    labels = ["Step cap", "Human gate", "Injection defence", "Fairness check", "Audit log"]
    keys = ["step_cap", "human_in_the_loop", "prompt_injection_defence", "fairness_check", "audit_log"]
    for col, label, key in zip(cols, labels, keys):
        val = guardrail_status.get(key, "—")
        with col:
            if "active" in str(val).lower() or "written" in str(val).lower():
                st.success(f"✅ {label}")
            else:
                st.warning(f"⏳ {label}")
            st.caption(str(val))

    st.divider()

    # Trajectory
    st.subheader(f"🔍 Reasoning Trajectory — {len(trajectory)} steps")

    for i, step in enumerate(trajectory, start=1):
        step_type = step.get("type", "unknown")

        if step_type == "thought":
            with st.expander(f"💭 Step {i}: Thought", expanded=False):
                st.markdown(step.get("content", ""))

        elif step_type == "action":
            tool = step.get("tool", "unknown")
            with st.expander(f"⚡ Step {i}: Action — `{tool}`", expanded=False):
                st.json({k: v for k, v in step.items() if k not in ("type",)})

        elif step_type == "observation":
            candidate = step.get("candidate", "")
            blocked = "guardrail" in step
            label = f"🔍 Step {i}: Observation — {candidate}"
            if blocked:
                label += " 🚫 INJECTION BLOCKED" if "injection" in step.get("guardrail", "") else " 🔒 GATE BLOCKED"
            with st.expander(label, expanded=False):
                st.json({k: v for k, v in step.items() if k not in ("type",)})

        elif step_type == "final_decision":
            st.success(f"✅ Step {i}: Final decision recorded — audit log at `{step.get('audit_log')}`")

    st.divider()

    # Audit log viewer
    st.subheader("📁 Decision Audit Log")
    if AUDIT_LOG.exists():
        raw = AUDIT_LOG.read_text()
        st.download_button(
            "⬇️ Download audit_log.json",
            data=raw,
            file_name="audit_log.json",
            mime="application/json",
        )
        with st.expander("View raw audit log"):
            st.json(json.loads(raw))
    else:
        st.info("No audit log file found. Run the agent to generate one.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    jd, resumes = _load_data()

    # Persistent approval state (session-scoped)
    if "approval_state" not in st.session_state:
        st.session_state.approval_state = {}

    # Always seed from audit_log.json if no in-memory run result exists yet.
    # This means the last run's results are shown immediately on page load
    # without needing to re-run the agent.
    if "record" not in st.session_state or st.session_state.get("record_source") == "disk":
        audit_data = _load_audit_log()
        if audit_data is not None:
            st.session_state.record = audit_data
            st.session_state.record_source = "disk"
    if "record" not in st.session_state:
        st.session_state.record = None

    guardrail_status = (
        st.session_state.record.get("guardrail_status")
        if st.session_state.record
        else None
    )

    _render_sidebar(jd, guardrail_status)

    st.title("TechVest Recruitment Agent")
    st.caption("Autonomous · Multi-Tool · LangGraph + GPT-4o Mini")

    # Run button
    col_run, col_status = st.columns([2, 5])
    with col_run:
        run_clicked = st.button("▶️ Run Agent", type="primary", use_container_width=True)
    with col_status:
        if st.session_state.record:
            shortlist = st.session_state.record.get("shortlist", [])
            source = st.session_state.get("record_source", "disk")
            if source == "disk":
                st.info(f"📂 Showing last saved run — {len(shortlist)} candidates. Click **Run Agent** to refresh.")
            else:
                st.success(f"✅ Live run complete — {len(shortlist)} candidates processed.")

    if run_clicked:
        with st.spinner("Agent running — parsing, scoring, and ranking candidates..."):
            try:
                from recruitment_agent.agent import run_agent
                record = run_agent(jd, resumes)
                st.session_state.record = record.model_dump()
                st.session_state.record_source = "memory"
                st.success("✅ Agent completed. Results below.")
                st.rerun()
            except Exception as exc:
                st.error(f"Agent error: {exc}")

    st.divider()

    tab1, tab2 = st.tabs(["📋 Shortlist", "🔍 Trajectory & Guardrails"])

    with tab1:
        _render_shortlist_tab(st.session_state.record, st.session_state.approval_state)

    with tab2:
        _render_trajectory_tab(st.session_state.record)


if __name__ == "__main__":
    main()
