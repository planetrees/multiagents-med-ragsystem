"""
API route definitions.

Endpoints:
  POST /api/v1/clinical/analyze        — Run the clinical pipeline on raw patient text
  GET  /api/v1/clinical/review/{id}    — Inspect a run that is paused for clinician review
  POST /api/v1/clinical/review/{id}    — Approve / reject the paused run (resumes the graph)
  POST /api/v1/clinical/icd10/search   — Search ICD-10 codes
  GET  /api/v1/clinical/icd10/{code}   — Look up one ICD-10 code
  POST /api/v1/clinical/ddi/check      — Check drug interactions

State isolation: every analyze call runs in a fresh server-assigned thread
``<principal>:<uuid>``. The client can neither choose nor guess another caller's thread,
and finished runs are deleted from the checkpointer (only awaiting-review runs persist).
"""

from __future__ import annotations

import re
import threading
import time
import uuid

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel, Field

from ..config.llm_signals import subscribe_rate_limit
from ..config.settings import get_settings
from ..graph.clinical_pipeline import get_pipeline
from ..observability import RequestTrace, current_trace, metrics, new_request_id
from ..security import require_principal
from ..services.drug_interaction import check_interactions
from ..services.icd10_service import get_drg_group, lookup_icd10, search_icd10_by_text
from .limiter import AdaptiveGate, Busy, ConcurrencyGate, expected_load, suggest_permits

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["Clinical Decision"])

# fatal_error.kind -> HTTP status (client input problem vs. upstream problem)
FATAL_KIND_TO_STATUS = {
    "empty_input": 422,
    "llm_bad_output": 502,
    "llm_unavailable": 503,
    "llm_transient": 503,
    "server_busy": 503,
}

_REVIEW_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_gate: ConcurrencyGate | None = None
_review_locks: dict[str, threading.Lock] = {}
_review_locks_guard = threading.Lock()


def get_gate() -> ConcurrencyGate:
    """Lazily built so tests/ops can change settings (or replace `_gate`) first."""
    global _gate
    if _gate is None:
        s = get_settings()
        if s.upstream_rpm_limit > 0:
            permits = suggest_permits(
                s.upstream_rpm_limit, s.calls_per_pipeline, s.pipeline_seconds,
                s.rpm_safety, s.service_instances,
            )
        else:
            permits = s.max_concurrent_analyses
        per_min, rpm = expected_load(permits, s.calls_per_pipeline, s.pipeline_seconds)
        logger.info("analyze_gate.configured", permits=permits, computed=s.upstream_rpm_limit > 0,
                    max_pipelines_per_min=round(per_min, 1), max_upstream_rpm=round(rpm, 1))
        if s.adaptive_concurrency:
            # `permits` is the ceiling; real 429s (seen by the httpx hook) lower the live limit.
            _gate = AdaptiveGate(
                permits, s.analyze_queue_timeout,
                decrease_factor=s.aimd_decrease_factor, increase_after=s.aimd_increase_after,
                cooldown=s.aimd_cooldown, jitter=s.aimd_jitter,
            )
            subscribe_rate_limit(_gate.on_rate_limited)
        else:
            _gate = ConcurrencyGate(permits, s.analyze_queue_timeout)
    return _gate


# Registered at import so /metrics shows the live admission limit even before the first request.
metrics.gauge("analyze_gate_limit", lambda: getattr(get_gate(), "limit", get_gate().max_concurrent))


def _retry_headers(status: int, retryable: bool, upstream_hint: int | None) -> dict[str, str]:
    """`Retry-After` only for 503 + retryable: tells clients how long to back off."""
    if status == 503 and retryable:
        return {"Retry-After": str(upstream_hint or get_settings().retry_after_default)}
    return {}


# ---- Request / Response models ----

class AnalyzeRequest(BaseModel):
    patient_description: str = Field(
        ...,
        min_length=10,
        max_length=20000,
        description="Free-text patient narrative",
        examples=[
            "45-year-old male presenting with fever (39.2°C) for 3 days, "
            "productive cough with yellow sputum, and right-sided chest pain. "
            "History of type 2 diabetes and hypertension. "
            "Current medications: metformin 500mg BID, lisinopril 10mg daily. "
            "Allergies: penicillin (rash). "
            "Labs: WBC 15,000/μL, CRP 85 mg/L, chest X-ray shows right lower lobe infiltrate."
        ],
    )
    thread_id: str | None = Field(
        default=None,
        description="Deprecated and ignored. Threads are assigned by the server so callers cannot share state.",
    )


class AnalyzeResponse(BaseModel):
    status: str = "completed"  # completed | awaiting_review | rejected_by_reviewer
    request_id: str | None = None
    review_id: str | None = None
    review_request: dict | None = None
    human_review: dict | None = None
    patient_info: dict | None = None
    diagnosis: dict | None = None
    treatment_plan: dict | None = None
    coding_result: dict | None = None
    audit_result: dict | None = None
    errors: list[str] = Field(default_factory=list)
    trace: dict | None = None


class ReviewRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    reviewer: str = Field(..., min_length=1, max_length=64, description="Clinician id (not a patient identifier)")
    note: str = Field(default="", max_length=500)


class ICD10SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Search text for ICD-10 codes")


class DDICheckRequest(BaseModel):
    new_drugs: list[str] = Field(..., min_length=1, description="Drugs to be prescribed")
    current_drugs: list[str] = Field(default_factory=list, description="Patient's current medications")


# ---- helpers ----

def _thread_id(principal: str, review_id: str) -> str:
    return f"{principal}:{review_id}"


def _review_lock(thread_id: str) -> threading.Lock:
    with _review_locks_guard:
        return _review_locks.setdefault(thread_id, threading.Lock())


def _interrupt_payload(result: dict) -> dict | None:
    pending = result.get("__interrupt__")
    if not pending:
        return None
    first = pending[0]
    return getattr(first, "value", first)


def _drop_thread(pipeline, thread_id: str) -> None:
    saver = getattr(pipeline, "checkpointer", None)
    if saver is not None and hasattr(saver, "delete_thread"):
        saver.delete_thread(thread_id)


def _execute(pipeline, payload, thread_id: str, request_id: str, route: str) -> tuple[dict, RequestTrace]:
    """Run (or resume) the graph under the admission gate with a request trace attached."""
    trace = RequestTrace(request_id)
    token = current_trace.set(trace)
    try:
        with get_gate().slot():
            result = pipeline.invoke(payload, config={"configurable": {"thread_id": thread_id}})
    finally:
        current_trace.reset(token)
    totals = trace.llm_totals()
    metrics.inc("llm_calls_total", totals["calls"], route=route)
    metrics.inc("llm_tokens_total", totals["input_tokens"], direction="input")
    metrics.inc("llm_tokens_total", totals["output_tokens"], direction="output")
    return result, trace


def _finish(pipeline, result: dict, trace: RequestTrace, thread_id: str, review_id: str,
            request_id: str, route: str, started: float) -> AnalyzeResponse:
    fatal = result.get("fatal_error")
    review_request = _interrupt_payload(result)
    summary = trace.summary()
    elapsed = time.perf_counter() - started

    if fatal:
        outcome = f"fatal_{fatal.get('kind')}"
    elif review_request is not None:
        outcome = "awaiting_review"
    elif (result.get("human_review") or {}).get("decision") == "rejected":
        outcome = "rejected_by_reviewer"
    else:
        outcome = "completed"
    metrics.inc("clinical_requests_total", route=route, outcome=outcome)
    metrics.observe("clinical_request_seconds", elapsed, route=route)

    if review_request is None:
        _drop_thread(pipeline, thread_id)  # nothing left to resume: do not retain PHI in the checkpointer
    logger.info("clinical.request", route=route, outcome=outcome, total_ms=summary["total_ms"],
                llm_calls=summary["llm"]["calls"], nodes=[(s["node"], s["status"]) for s in summary["spans"]])

    if fatal:
        status = FATAL_KIND_TO_STATUS.get(fatal.get("kind"), 500)
        retryable = fatal.get("retryable", False)
        raise HTTPException(
            status_code=status,
            detail={"kind": fatal.get("kind"), "message": fatal.get("message"),
                    "retryable": retryable, "reason": fatal.get("reason"), "request_id": request_id},
            headers={**_retry_headers(status, retryable, fatal.get("retry_after")), "X-Request-ID": request_id},
        )

    if review_request is not None:
        status_text = "awaiting_review"
    elif outcome == "rejected_by_reviewer":
        status_text = "rejected_by_reviewer"
    else:
        status_text = "completed"
    return AnalyzeResponse(
        status=status_text,
        request_id=request_id,
        review_id=review_id if review_request is not None else None,
        review_request=review_request,
        human_review=result.get("human_review"),
        patient_info=result.get("patient_info"),
        diagnosis=result.get("diagnosis"),
        treatment_plan=result.get("treatment_plan"),
        coding_result=result.get("coding_result"),
        audit_result=result.get("audit_result"),
        errors=result.get("errors", []),
        trace=summary,
    )


def _busy_error(request_id: str) -> HTTPException:
    metrics.inc("http_rejected_total", reason="server_busy")
    return HTTPException(
        status_code=503,
        detail={"kind": "server_busy", "message": "Too many analyses in progress; retry shortly",
                "retryable": True, "request_id": request_id},
        headers=_retry_headers(503, True, None),
    )


def _internal_error(exc: Exception, request_id: str, route: str) -> HTTPException:
    # Never echo str(exc): validation/LLM errors can carry patient text.
    logger.error("clinical.internal_error", route=route, error_type=type(exc).__name__, request_id=request_id)
    metrics.inc("clinical_requests_total", route=route, outcome="internal_error")
    return HTTPException(status_code=500, detail={"kind": "internal_error", "request_id": request_id},
                         headers={"X-Request-ID": request_id})


def _respond(response_json: AnalyzeResponse):
    from fastapi.responses import JSONResponse

    code = 202 if response_json.status == "awaiting_review" else 200
    return JSONResponse(status_code=code, content=response_json.model_dump(mode="json"),
                        headers={"X-Request-ID": response_json.request_id or ""})


# ---- Endpoints ----

@router.post("/clinical/analyze", response_model=AnalyzeResponse, status_code=200,
             responses={202: {"model": AnalyzeResponse, "description": "Paused for clinician review"}})
def analyze_patient(req: AnalyzeRequest, request: Request, principal: str = Depends(require_principal)):  # sync def -> threadpool
    """
    Run the clinical pipeline.

    Intake -> Diagnosis -> Treatment -> (HumanReview if a blocking drug conflict remains) -> Coding -> Audit.
    Returns 202 + ``review_id`` when a clinician must decide before coding/audit continue.
    """
    request_id = new_request_id(getattr(request.state, "request_id", None))
    started = time.perf_counter()
    review_id = uuid.uuid4().hex
    thread_id = _thread_id(principal, review_id)
    pipeline = get_pipeline()
    try:
        result, trace = _execute(pipeline, {"raw_input": req.patient_description}, thread_id, request_id, "analyze")
        return _respond(_finish(pipeline, result, trace, thread_id, review_id, request_id, "analyze", started))
    except Busy:
        raise _busy_error(request_id) from None
    except HTTPException:
        _drop_thread(pipeline, thread_id)
        raise
    except Exception as exc:
        _drop_thread(pipeline, thread_id)
        raise _internal_error(exc, request_id, "analyze") from None


def _pending_review(pipeline, thread_id: str):
    """Return the interrupt payload for a paused thread, or None. Same answer for 'missing' and 'not yours'."""
    snapshot = pipeline.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.next:
        return None
    for task in snapshot.tasks:
        for pending in getattr(task, "interrupts", ()) or ():
            return getattr(pending, "value", pending)
    return None


@router.get("/clinical/review/{review_id}")
def get_review(review_id: str, principal: str = Depends(require_principal)):
    if not _REVIEW_ID_RE.match(review_id):
        raise HTTPException(status_code=404, detail={"kind": "review_not_found"})
    pending = _pending_review(get_pipeline(), _thread_id(principal, review_id))
    if pending is None:
        raise HTTPException(status_code=404, detail={"kind": "review_not_found"})
    return {"review_id": review_id, "status": "awaiting_review", "review_request": pending}


@router.post("/clinical/review/{review_id}", response_model=AnalyzeResponse)
def submit_review(review_id: str, body: ReviewRequest, request: Request,
                  principal: str = Depends(require_principal)):
    """Resume a paused run. Only an explicit ``approve`` continues; ``reject`` ends the run."""
    request_id = new_request_id(getattr(request.state, "request_id", None))
    started = time.perf_counter()
    if not _REVIEW_ID_RE.match(review_id):
        raise HTTPException(status_code=404, detail={"kind": "review_not_found"})
    thread_id = _thread_id(principal, review_id)
    pipeline = get_pipeline()
    with _review_lock(thread_id):  # two clinicians submitting at once must not both resume the run
        if _pending_review(pipeline, thread_id) is None:
            raise HTTPException(status_code=404, detail={"kind": "review_not_found"})
        try:
            result, trace = _execute(
                pipeline, Command(resume=body.model_dump()), thread_id, request_id, "review")
            return _respond(_finish(pipeline, result, trace, thread_id, review_id, request_id, "review", started))
        except Busy:
            raise _busy_error(request_id) from None
        except HTTPException:
            raise
        except Exception as exc:
            raise _internal_error(exc, request_id, "review") from None


@router.post("/clinical/icd10/search")
async def search_icd10(req: ICD10SearchRequest):
    """Search ICD-10 codes by text description."""
    results = search_icd10_by_text(req.query)
    return {"query": req.query, "results": results, "count": len(results)}


@router.get("/clinical/icd10/{code}")
async def get_icd10(code: str):
    """Look up a specific ICD-10 code."""
    result = lookup_icd10(code)
    if not result:
        raise HTTPException(status_code=404, detail=f"ICD-10 code {code} not found")
    drg = get_drg_group(code)
    return {"icd10": result, "drg_group": drg}


@router.post("/clinical/ddi/check")
async def check_ddi(req: DDICheckRequest):
    """Check drug-drug interactions."""
    interactions = check_interactions(req.new_drugs, req.current_drugs)
    return {
        "new_drugs": req.new_drugs,
        "current_drugs": req.current_drugs,
        "interactions": interactions,
        "interaction_count": len(interactions),
        "has_major_interaction": any(i["severity"] in ("major", "contraindicated") for i in interactions),
    }
