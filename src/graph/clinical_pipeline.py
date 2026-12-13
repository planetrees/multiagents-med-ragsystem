"""
LangGraph clinical decision pipeline orchestrator (the "harness" around the LLM nodes).

    Intake --(fatal/no data)--> END
       |
       v
    Diagnosis --(fatal)--> END
       |
       v
    Treatment --(rule engine still blocks the plan)--> HumanReview --(rejected)--> END
       |                                                    |
       |                                                    +--(approved)--+
       v                                                                   v
    (clean / warning) ------------------------------------------------>  Coding -> Audit -> END

Harness policies that live here (not in the model):
  * fail-fast on fatal errors (no downstream LLM calls on empty input);
  * bounded loops: no back-edges; generate->verify->replan budgets live in the agents;
  * human-in-the-loop: an unresolved blocking drug conflict pauses the graph with
    ``interrupt()``; the run survives a restart when a durable checkpointer is used;
    the default decision is DENY (anything other than an explicit approve ends the run);
  * every node is wrapped by ``traced_node`` so each request has per-node spans.

Historical note: the intake<->diagnosis back-edge was removed. Intake never receives
new user input between rounds, so looping could not converge (see Q07/Q14).
"""

from __future__ import annotations

from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from ..agents.audit_agent import audit_agent
from ..agents.coding_agent import coding_agent
from ..agents.diagnosis_agent import diagnosis_agent
from ..agents.intake_agent import intake_agent
from ..agents.treatment_agent import treatment_agent
from ..config.settings import get_settings
from ..observability.trace import traced_node
from .state import ClinicalState

# Kept for tests / future HITL resume budget; the empty intake loop is gone.
MAX_DIAGNOSIS_ROUNDS = 2


def _route_after_intake(state: ClinicalState) -> str:
    """Fail fast: no usable patient_info (or a fatal error) -> stop instead of burning LLM calls."""
    if state.fatal_error or not state.patient_info:
        return "end"
    return "diagnosis"


def _route_after_diagnosis(state: ClinicalState) -> str:
    """Fatal LLM/system failures end the graph; missing clinical info is annotated and we proceed."""
    if state.fatal_error or not state.diagnosis:
        return "end"
    return "treatment"


def needs_human_review(state: ClinicalState) -> bool:
    """True when the deterministic rule engine still blocks the (already replanned) treatment plan."""
    safety = (state.treatment_plan or {}).get("safety_review") or {}
    return bool(safety.get("blocking"))


def route_after_treatment(state: ClinicalState, hitl: bool = True) -> str:
    return "human_review" if hitl and needs_human_review(state) else "coding"


def route_after_review(state: ClinicalState) -> str:
    """Default deny: only an explicit approval continues to coding."""
    decision = (state.human_review or {}).get("decision")
    return "coding" if decision == "approved" else "end"


def build_review_request(state: ClinicalState) -> dict:
    """What the clinician sees. Drug names and rule findings only: no free text, no demographics."""
    safety = (state.treatment_plan or {}).get("safety_review") or {}
    meds = [
        (m.get("generic_name") or m.get("drug_name") or "?")
        for m in (state.treatment_plan or {}).get("medications") or []
        if isinstance(m, dict)
    ]
    return {
        "kind": "treatment_safety_review",
        "status": safety.get("status"),
        "replans": safety.get("replans", 0),
        "medications": meds,
        "ddi_findings": safety.get("ddi_findings", []),
        "allergy_findings": safety.get("allergy_findings", []),
        "llm_flagged_conflicts": safety.get("llm_flagged_conflicts", []),
        "coverage_note": safety.get("coverage_note"),
    }


def human_review_node(state: ClinicalState) -> dict:
    """Pause for a clinician. Must stay free of side effects: LangGraph re-runs the node on resume."""
    request = build_review_request(state)
    answer = interrupt(request)  # returns the value passed to Command(resume=...)
    answer = answer if isinstance(answer, dict) else {}
    approved = answer.get("decision") == "approve"
    return {
        "human_review": {
            "required": True,
            "decision": "approved" if approved else "rejected",
            "reviewer": str(answer.get("reviewer", ""))[:64],
            "note": str(answer.get("note", ""))[:500],
            "decided_at": datetime.now(timezone.utc).isoformat(),
        },
        "current_agent": "human_review",
    }


def build_clinical_pipeline(checkpointer=None, hitl: bool | None = None):
    """
    Construct and compile the clinical decision LangGraph pipeline.

    Returns a compiled graph. Invoke with:
        result = pipeline.invoke({"raw_input": "..."}, config={"configurable": {"thread_id": ...}})
    When the run pauses for review, ``result["__interrupt__"]`` is set; resume with
    ``pipeline.invoke(Command(resume={"decision": "approve", ...}), config=<same thread>)``.
    """
    if hitl is None:
        hitl = get_settings().hitl_enabled
    workflow = StateGraph(ClinicalState)

    workflow.add_node("intake", traced_node("intake", intake_agent))
    workflow.add_node("diagnosis", traced_node("diagnosis", diagnosis_agent))
    workflow.add_node("treatment", traced_node("treatment", treatment_agent))
    workflow.add_node("coding", traced_node("coding", coding_agent))
    workflow.add_node("audit", traced_node("audit", audit_agent))

    workflow.set_entry_point("intake")
    workflow.add_conditional_edges("intake", _route_after_intake, {"diagnosis": "diagnosis", "end": END})
    workflow.add_conditional_edges("diagnosis", _route_after_diagnosis, {"treatment": "treatment", "end": END})

    if hitl:
        workflow.add_node("human_review", traced_node("human_review", human_review_node))
        workflow.add_conditional_edges(
            "treatment",
            lambda s: route_after_treatment(s, hitl=True),
            {"human_review": "human_review", "coding": "coding"},
        )
        workflow.add_conditional_edges("human_review", route_after_review, {"coding": "coding", "end": END})
    else:
        workflow.add_edge("treatment", "coding")

    workflow.add_edge("coding", "audit")
    workflow.add_edge("audit", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


def make_checkpointer():
    """Durable SQLite saver when CHECKPOINT_DB is set (and expired threads purged), else in-memory."""
    settings = get_settings()
    if not settings.checkpoint_db:
        return MemorySaver()
    from .checkpoint_sqlite import SqliteCheckpointSaver

    saver = SqliteCheckpointSaver(settings.checkpoint_db)
    saver.purge_older_than(settings.checkpoint_ttl_seconds)
    return saver


# Convenience singleton
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = build_clinical_pipeline(checkpointer=make_checkpointer())
    return _pipeline
