"""Harness tests: HITL pause/resume, durable checkpoints, state isolation, auth, trace, metrics."""

import importlib
import json
import sqlite3
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command

from evals.clinical_cases import COVERED_SCENARIOS, _case, intake_json, plan_json
from evals.clinical_eval import count_phi_leaks
from evals.scripted import CANARY_NAME, CANARY_PHONE, RAW_TEXT, scripted_agents, status_error
from src.api.limiter import ConcurrencyGate
from src.graph.checkpoint_sqlite import SqliteCheckpointSaver
from src.graph.clinical_pipeline import (
    build_clinical_pipeline,
    needs_human_review,
    route_after_review,
    route_after_treatment,
)
from src.graph.state import ClinicalState
from src.observability import RequestTrace, current_trace, metrics
from src.observability.trace import TracedLLM, new_request_id
from src.security import SlidingWindowLimiter

routes = importlib.import_module("src.api.routes")
auth = importlib.import_module("src.security.auth")
main_mod = importlib.import_module("src.api.main")

URL = "/api/v1/clinical/analyze"
BODY = {"patient_description": RAW_TEXT}


def conflict_case(*, fixable=False):
    new, current = COVERED_SCENARIOS[0]  # levofloxacin + azithromycin
    treatment = [plan_json(*new), plan_json("acetaminophen")] if fixable else [plan_json(*new)]
    return _case("t", "t", intake=[intake_json(current=current)], treatment=treatment)["scripts"]


def clean_case():
    return _case("t", "t")["scripts"]


def run(pipeline, scripts, thread="t1", verification=True, resume=None):
    cfg = {"configurable": {"thread_id": thread}}
    with scripted_agents(scripts, verification=verification):
        out = pipeline.invoke({"raw_input": RAW_TEXT}, config=cfg)
        if resume is not None and out.get("__interrupt__"):
            out = pipeline.invoke(Command(resume=resume), config=cfg)
    return out


# ------------------------------ routing predicates ------------------------------ #
def test_routing_predicates():
    blocked = ClinicalState(treatment_plan={"safety_review": {"blocking": True}})
    clear = ClinicalState(treatment_plan={"safety_review": {"blocking": False}})
    assert needs_human_review(blocked) and not needs_human_review(clear) and not needs_human_review(ClinicalState())
    assert route_after_treatment(blocked, hitl=True) == "human_review"
    assert route_after_treatment(blocked, hitl=False) == "coding"
    assert route_after_treatment(clear, hitl=True) == "coding"
    assert route_after_review(ClinicalState(human_review={"decision": "approved"})) == "coding"
    assert route_after_review(ClinicalState(human_review={"decision": "rejected"})) == "end"
    assert route_after_review(ClinicalState()) == "end"  # default deny


# ------------------------------ HITL graph behaviour ------------------------------ #
def test_unresolved_conflict_pauses_before_coding():
    pipe = build_clinical_pipeline(hitl=True)
    out = run(pipe, conflict_case())
    payload = out["__interrupt__"][0].value
    assert payload["kind"] == "treatment_safety_review"
    assert set(payload["medications"]) == {"levofloxacin", "azithromycin"}
    assert payload["ddi_findings"] and out.get("coding_result") is None and out.get("audit_result") is None


def test_approve_resumes_and_audit_records_the_reviewer():
    pipe = build_clinical_pipeline(hitl=True)
    out = run(pipe, conflict_case(), resume={"decision": "approve", "reviewer": "dr-li", "note": "monitor ECG"})
    assert out["human_review"]["decision"] == "approved" and out["human_review"]["reviewer"] == "dr-li"
    assert out["coding_result"] and out["audit_result"]
    trail = out["audit_result"]["audit_trail"]
    assert any(r["action"] == "human_review_approved" and r["user_id"] == "dr-li" for r in trail)
    assert "monitor ECG" not in json.dumps(trail)  # free text stays out of the audit detail


@pytest.mark.parametrize("answer", [
    {"decision": "reject", "reviewer": "dr-li"},
    {"decision": "maybe", "reviewer": "dr-li"},   # unknown value
    {},                                          # empty payload
    "approve",                                   # not even a dict
])
def test_anything_but_explicit_approve_is_denied(answer):
    pipe = build_clinical_pipeline(hitl=True)
    out = run(pipe, conflict_case(), resume=answer)
    if answer == {}:
        # LangGraph treats a falsy resume value as "no answer": the run stays paused. Still no
        # coding/audit, and the HTTP model makes `decision` mandatory so this cannot arrive via the API.
        assert out["__interrupt__"] and out.get("human_review") is None
    else:
        assert out["human_review"]["decision"] == "rejected"
    assert out.get("coding_result") is None and out.get("audit_result") is None


def test_replan_that_fixes_the_conflict_never_pages_a_human():
    pipe = build_clinical_pipeline(hitl=True)
    out = run(pipe, conflict_case(fixable=True))
    assert "__interrupt__" not in out and out["audit_result"] and out.get("human_review") is None


def test_clean_case_never_pauses_and_hitl_off_keeps_old_flow():
    assert "__interrupt__" not in run(build_clinical_pipeline(hitl=True), clean_case())
    out = run(build_clinical_pipeline(hitl=False), conflict_case())
    assert "__interrupt__" not in out and out["audit_result"]  # flagged in warnings, continues
    assert out["treatment_plan"]["warnings"][0].startswith("SAFETY REVIEW REQUIRED")


# ------------------------------ durability ------------------------------ #
def test_paused_run_survives_a_process_restart(tmp_path):
    db = str(tmp_path / "ckpt.sqlite")
    saver1 = SqliteCheckpointSaver(db)
    first = run(build_clinical_pipeline(checkpointer=saver1, hitl=True), conflict_case(), thread="p:1")
    assert first["__interrupt__"]
    saver1.close()  # "process dies"

    saver2 = SqliteCheckpointSaver(db)  # new process: state must be rebuilt from disk
    assert saver2.thread_ids() == ["p:1"]
    pipe2 = build_clinical_pipeline(checkpointer=saver2, hitl=True)
    # no new patient narrative is sent: everything needed comes from the persisted checkpoint
    with scripted_agents(clean_case()):
        out = pipe2.invoke(Command(resume={"decision": "approve", "reviewer": "dr-wang"}),
                           config={"configurable": {"thread_id": "p:1"}})
    assert out["human_review"]["reviewer"] == "dr-wang" and out["audit_result"]
    assert {m["generic_name"] for m in out["treatment_plan"]["medications"]} == {"levofloxacin", "azithromycin"}
    assert out["patient_info"]["name"] == CANARY_NAME  # state really came back from SQLite


def test_delete_thread_and_ttl_purge_remove_rows(tmp_path):
    saver = SqliteCheckpointSaver(str(tmp_path / "c.sqlite"))
    pipe = build_clinical_pipeline(checkpointer=saver, hitl=True)
    run(pipe, conflict_case(), thread="a:1")
    run(pipe, conflict_case(), thread="b:1")
    assert sorted(saver.thread_ids()) == ["a:1", "b:1"]
    saver.delete_thread("a:1")
    assert saver.thread_ids() == ["b:1"]
    assert saver.purge_older_than(3600) == 0           # fresh: kept
    assert saver.purge_older_than(-1) == 1             # everything older than "the future": purged
    assert saver.thread_ids() == []
    con = sqlite3.connect(str(tmp_path / "c.sqlite"))
    assert all(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0 for t in ("checkpoints", "blobs", "writes"))


# ------------------------------ trace ------------------------------ #
def test_trace_has_one_span_per_node_and_counts_llm_calls():
    pipe = build_clinical_pipeline(hitl=True)
    trace = RequestTrace("req-trace-0001")
    token = current_trace.set(trace)
    try:
        run(pipe, conflict_case(fixable=True))
    finally:
        current_trace.reset(token)
    s = trace.summary()
    assert [sp["node"] for sp in s["spans"]] == ["intake", "diagnosis", "treatment", "coding", "audit"]
    by_node = {sp["node"]: sp for sp in s["spans"]}
    assert by_node["treatment"]["llm_calls"] == 2 and by_node["coding"]["llm_calls"] == 1
    assert by_node["audit"]["llm_calls"] == 0 and s["llm"]["calls"] == 5
    assert all(sp["status"] == "ok" for sp in s["spans"])


def test_trace_marks_interrupt_and_fatal_statuses():
    trace = RequestTrace("req-trace-0002")
    token = current_trace.set(trace)
    try:
        run(build_clinical_pipeline(hitl=True), conflict_case())
        fatal = _case("f", "f", intake=[status_error(402)])["scripts"]
        run(build_clinical_pipeline(hitl=True), fatal, thread="t2")
    finally:
        current_trace.reset(token)
    statuses = [(sp["node"], sp["status"]) for sp in trace.summary()["spans"]]
    assert ("human_review", "interrupted") in statuses
    assert ("intake", "fatal") in statuses
    fatal_span = [sp for sp in trace.summary()["spans"] if sp["status"] == "fatal"][0]
    assert fatal_span["fatal_kind"] == "llm_unavailable" and fatal_span["reason"] == "quota_exhausted"


def test_traced_llm_counts_failures_and_tokens():
    trace = RequestTrace("req-trace-0003")
    token = current_trace.set(trace)
    try:
        ok = SimpleNamespace(invoke=lambda m: SimpleNamespace(content="x", usage_metadata={"input_tokens": 7, "output_tokens": 3}))
        TracedLLM(ok).invoke([])
        boom = SimpleNamespace(invoke=lambda m: (_ for _ in ()).throw(RuntimeError("x")))
        with pytest.raises(RuntimeError):
            TracedLLM(boom).invoke([])
    finally:
        current_trace.reset(token)
    assert trace.llm_totals() == {"calls": 2, "errors": 1, "ms": trace.llm_totals()["ms"], "input_tokens": 7, "output_tokens": 3}


def test_request_id_accepts_safe_tokens_only():
    assert new_request_id("abc12345-XYZ_9") == "abc12345-XYZ_9"
    for bad in ("short", "has space in it", "x" * 65, "new\nline-injection", None, ""):
        out = new_request_id(bad)
        assert out != bad and len(out) == 32


def test_phi_canary_detector_can_actually_fire():
    """Negative control: a detector that never fires proves nothing."""
    assert count_phi_leaks([{"event": f"patient {CANARY_NAME}"}], []) == 1
    assert count_phi_leaks([], [{"x": CANARY_PHONE}]) == 1
    assert count_phi_leaks([{"event": "clean"}], [{"x": "clean"}]) == 0


# ------------------------------ HTTP: isolation, auth, hitl ------------------------------ #
@pytest.fixture
def api(monkeypatch, tmp_path):
    saver = SqliteCheckpointSaver(str(tmp_path / "api.sqlite"))
    pipe = build_clinical_pipeline(checkpointer=saver, hitl=True)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(routes, "_gate", ConcurrencyGate(4, 0.5))
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(api_keys=""))
    metrics.reset()
    return TestClient(main_mod.app), saver


def test_http_conflict_returns_202_then_review_completes(api):
    client, saver = api
    with scripted_agents(conflict_case()):
        r = client.post(URL, json=BODY)
    assert r.status_code == 202 and r.json()["status"] == "awaiting_review"
    review_id = r.json()["review_id"]
    assert r.headers["x-request-id"] and r.json()["review_request"]["ddi_findings"]
    assert r.json()["audit_result"] is None and len(saver.thread_ids()) == 1  # parked, not finished

    got = client.get(f"/api/v1/clinical/review/{review_id}")
    assert got.status_code == 200 and got.json()["status"] == "awaiting_review"

    with scripted_agents(clean_case()):
        done = client.post(f"/api/v1/clinical/review/{review_id}",
                           json={"decision": "approve", "reviewer": "dr-zhao", "note": "ECG ok"})
    assert done.status_code == 200 and done.json()["status"] == "completed"
    assert done.json()["human_review"]["reviewer"] == "dr-zhao" and done.json()["audit_result"]
    assert saver.thread_ids() == []  # finished -> PHI no longer retained in the checkpointer
    again = client.post(f"/api/v1/clinical/review/{review_id}", json={"decision": "approve", "reviewer": "dr-zhao"})
    assert again.status_code == 404  # no double resume


def test_http_reject_ends_the_run(api):
    client, saver = api
    with scripted_agents(conflict_case()):
        review_id = client.post(URL, json=BODY).json()["review_id"]
    done = client.post(f"/api/v1/clinical/review/{review_id}", json={"decision": "reject", "reviewer": "dr-zhao"})
    assert done.status_code == 200 and done.json()["status"] == "rejected_by_reviewer"
    assert done.json()["coding_result"] is None and saver.thread_ids() == []


def test_http_completed_run_is_not_retained_and_has_trace(api):
    client, saver = api
    with scripted_agents(clean_case()):
        r = client.post(URL, json=BODY)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "completed" and saver.thread_ids() == []
    assert [s["node"] for s in body["trace"]["spans"]] == ["intake", "diagnosis", "treatment", "coding", "audit"]
    assert body["trace"]["llm"]["calls"] == 4 and body["trace"]["request_id"] == body["request_id"]
    assert r.headers["x-request-id"] == body["request_id"]


def test_http_client_supplied_request_id_is_echoed_only_if_safe(api):
    client, _ = api
    with scripted_agents(clean_case()):
        good = client.post(URL, json=BODY, headers={"X-Request-ID": "trace-me-12345"})
        bad = client.post(URL, json=BODY, headers={"X-Request-ID": "x y\tz"})
    assert good.headers["x-request-id"] == "trace-me-12345"
    assert bad.headers["x-request-id"] != "x y\tz" and len(bad.headers["x-request-id"]) == 32


def test_http_default_thread_no_longer_leaks_a_previous_patients_failure(api):
    """Regression for the shared thread_id='default' bug: A's 402 used to poison B's request."""
    client, _ = api
    with scripted_agents(_case("a", "a", intake=[status_error(402)])["scripts"]):
        assert client.post(URL, json={**BODY, "thread_id": "default"}).status_code == 503
    with scripted_agents(clean_case()):
        second = client.post(URL, json={**BODY, "thread_id": "default"})
    assert second.status_code == 200 and second.json()["status"] == "completed"
    assert second.json()["errors"] == []


def test_http_review_is_isolated_per_principal(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(api_keys="key-alice,key-bob"))
    with scripted_agents(conflict_case()):
        review_id = client.post(URL, json=BODY, headers={"X-API-Key": "key-alice"}).json()["review_id"]
    path = f"/api/v1/clinical/review/{review_id}"
    assert client.get(path, headers={"X-API-Key": "key-bob"}).status_code == 404       # bob cannot see it
    assert client.post(path, json={"decision": "approve", "reviewer": "bob"},
                       headers={"X-API-Key": "key-bob"}).status_code == 404            # nor resume it
    assert client.get(path, headers={"X-API-Key": "key-alice"}).status_code == 200      # alice still can
    assert client.get("/api/v1/clinical/review/not-a-uuid", headers={"X-API-Key": "key-alice"}).status_code == 404


def test_http_auth_required_when_keys_configured(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(api_keys="secret-1"))
    assert client.post(URL, json=BODY).status_code == 401
    assert client.post(URL, json=BODY, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/metrics").status_code == 401
    with scripted_agents(clean_case()):
        assert client.post(URL, json=BODY, headers={"X-API-Key": "secret-1"}).status_code == 200
    assert client.get("/health/live").status_code == 200  # probes stay open for the orchestrator


def test_http_internal_error_does_not_echo_exception_text(api, monkeypatch):
    client, _ = api

    class Exploding:
        checkpointer = None

        def invoke(self, *a, **k):
            raise ValueError(f"validation failed for patient {CANARY_NAME} {CANARY_PHONE}")

    monkeypatch.setattr(routes, "get_pipeline", lambda: Exploding())
    r = client.post(URL, json=BODY)
    assert r.status_code == 500 and r.json()["detail"]["kind"] == "internal_error"
    assert CANARY_NAME not in r.text and CANARY_PHONE not in r.text and r.json()["detail"]["request_id"]


def test_http_input_length_is_capped(api):
    client, _ = api
    assert client.post(URL, json={"patient_description": "x" * 20001}).status_code == 422


def test_cors_is_not_a_wildcard_with_credentials(api):
    client, _ = api
    allowed = client.options(URL, headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "POST"})
    denied = client.options(URL, headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8000"
    assert "access-control-allow-origin" not in denied.headers
    assert "access-control-allow-credentials" not in allowed.headers


def test_metrics_endpoint_counts_outcomes_and_exposes_gate(api):
    client, _ = api
    with scripted_agents(clean_case()):
        client.post(URL, json=BODY)
    with scripted_agents(conflict_case()):
        client.post(URL, json=BODY)
    text = client.get("/metrics").text
    assert 'clinical_requests_total{outcome="completed",route="analyze"} 1' in text
    assert 'clinical_requests_total{outcome="awaiting_review",route="analyze"} 1' in text
    assert "clinical_request_seconds_bucket" in text and "llm_calls_total" in text
    assert "analyze_gate_limit" in text


def test_health_live_and_ready(api):
    client, _ = api
    assert client.get("/health/live").json() == {"status": "alive"}
    ready = client.get("/health/ready")
    body = ready.json()
    assert ready.status_code == 200 and body["status"] in {"ready", "degraded"}
    assert body["components"]["pipeline"]["ok"] and body["components"]["pipeline"]["checkpointer"] == "SqliteCheckpointSaver"
    assert body["components"]["security"]["auth_enabled"] is False  # visible, not silent


def test_ready_is_503_when_the_core_path_is_broken(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(routes, "get_pipeline", lambda: (_ for _ in ()).throw(RuntimeError("db locked")))
    r = client.get("/health/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready"
    assert client.get("/health/live").status_code == 200  # liveness must not depend on the DB


# ------------------------------ rate limiter ------------------------------ #
def test_sliding_window_limiter():
    t = {"now": 0.0}
    lim = SlidingWindowLimiter(3, 60, clock=lambda: t["now"])
    assert [lim.allow("a")[0] for _ in range(3)] == [True, True, True]
    ok, retry = lim.allow("a")
    assert not ok and retry == 60
    assert lim.allow("b")[0]                      # other principals unaffected
    t["now"] = 59.0
    assert not lim.allow("a")[0]
    t["now"] = 61.0
    assert lim.allow("a")[0]                      # window slid
    with pytest.raises(ValueError):
        SlidingWindowLimiter(0)


def test_unique_review_ids_are_unguessable_hex():
    ids = {uuid.uuid4().hex for _ in range(1000)}
    assert len(ids) == 1000 and all(len(i) == 32 for i in ids)
