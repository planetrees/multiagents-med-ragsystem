"""Offline tests: 429 classification, Retry-After, concurrency gate (no network)."""

import importlib
import threading
import time

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from src.api.limiter import Busy, ConcurrencyGate
from src.config.llm_errors import (
    classify_llm_error,
    failure_reason,
    is_quota_exhausted,
    retry_after_seconds,
)
from src.graph.state import ClinicalState

routes = importlib.import_module("src.api.routes")
intake_mod = importlib.import_module("src.agents.intake_agent")


def status_error(code, body=None, headers=None, message="err"):
    req = httpx.Request("POST", "http://fake")
    resp = httpx.Response(code, request=req, headers=headers or {})
    return openai.APIStatusError(message, response=resp, body=body)


# ------------------------- 429: rate limit vs quota ------------------------- #
def test_plain_429_is_rate_limit_transient():
    e = status_error(429)
    assert classify_llm_error(e) == "transient" and failure_reason(e) == "rate_limited"


def test_429_with_rate_limit_code_is_transient():
    e = status_error(429, body={"code": "rate_limit_exceeded", "message": "Rate limit reached"})
    assert classify_llm_error(e) == "transient"


@pytest.mark.parametrize("body,message", [
    ({"code": "insufficient_quota"}, "err"),
    ({"error": {"code": "insufficient_balance"}}, "err"),              # nested body shape
    (None, "You exceeded your current quota, please check your plan"),  # message-only vendors
    ({"code": "account_overdue"}, "err"),
])
def test_429_quota_exhausted_is_fatal(body, message):
    e = status_error(429, body=body, message=message)
    assert is_quota_exhausted(e)
    assert classify_llm_error(e) == "fatal" and failure_reason(e) == "quota_exhausted"


def test_402_is_quota_exhausted():
    assert failure_reason(status_error(402)) == "quota_exhausted"


def test_other_reasons():
    assert failure_reason(status_error(401)) == "auth_or_permission"
    assert failure_reason(status_error(503)) == "server_error"
    assert failure_reason(openai.APITimeoutError(httpx.Request("POST", "http://x"))) == "timeout"


# ------------------------------ Retry-After parse ------------------------------ #
@pytest.mark.parametrize("headers,expected", [
    ({"retry-after": "7"}, 7),
    ({"retry-after": "0.2"}, 1),            # clamped up to >= 1s
    ({"retry-after": "9999"}, 120),         # clamped down: never tell clients to wait hours
    ({"retry-after-ms": "2500"}, 3),        # ms header wins, rounded up
    ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),  # HTTP-date unsupported -> None
    ({}, None),
])
def test_retry_after_parsing(headers, expected):
    assert retry_after_seconds(status_error(429, headers=headers)) == expected


def test_retry_after_none_for_non_http_errors():
    assert retry_after_seconds(RuntimeError("x")) is None


# --------------------- intake propagates reason/retry_after --------------------- #
def run_intake(monkeypatch, exc):
    class Boom:
        def invoke(self, messages):
            raise exc
    monkeypatch.setattr(intake_mod, "get_chat_model", lambda temperature=0.1: Boom())
    return intake_mod.intake_agent(ClinicalState(raw_input="some narrative text"))


def test_intake_429_rate_limit_carries_retry_after(monkeypatch):
    out = run_intake(monkeypatch, status_error(429, headers={"retry-after": "7"}))
    fe = out["fatal_error"]
    assert fe["kind"] == "llm_transient" and fe["retryable"] and fe["retry_after"] == 7
    assert fe["reason"] == "rate_limited"


def test_intake_429_quota_is_not_retryable(monkeypatch):
    out = run_intake(monkeypatch, status_error(429, body={"code": "insufficient_quota"}, headers={"retry-after": "7"}))
    fe = out["fatal_error"]
    assert fe["kind"] == "llm_unavailable" and not fe["retryable"] and fe["retry_after"] is None
    assert fe["reason"] == "quota_exhausted"


# --------------------------------- gate --------------------------------- #
def test_gate_rejects_when_full_and_recovers():
    gate = ConcurrencyGate(max_concurrent=1, wait_timeout=0.05)
    with gate.slot():
        with pytest.raises(Busy):
            with gate.slot():
                pass
    with gate.slot():  # permit returned after the first block exited
        pass


def test_gate_releases_on_exception():
    gate = ConcurrencyGate(1, 0.05)
    with pytest.raises(RuntimeError):
        with gate.slot():
            raise RuntimeError("boom")
    with gate.slot():
        pass


def test_gate_caps_real_concurrency():
    gate = ConcurrencyGate(max_concurrent=2, wait_timeout=5)
    lock, state = threading.Lock(), {"now": 0, "max": 0}

    def work():
        with gate.slot():
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.05)
            with lock:
                state["now"] -= 1

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert state["max"] == 2


def test_gate_rejects_bad_config():
    with pytest.raises(ValueError):
        ConcurrencyGate(0, 1)


# ------------------------------ HTTP behaviour ------------------------------ #
class FakePipeline:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def invoke(self, payload, config=None):
        self.calls += 1
        return self.result


@pytest.fixture
def client(monkeypatch):
    app = importlib.import_module("src.api.main").app
    monkeypatch.setattr(routes, "_gate", ConcurrencyGate(1, 0.05))

    def install(result):
        pipe = FakePipeline(result)
        monkeypatch.setattr(routes, "get_pipeline", lambda: pipe)
        return pipe

    return TestClient(app), install


BODY = {"patient_description": "45-year-old male with fever and cough for three days"}


def test_http_503_retryable_has_retry_after_header(client):
    c, install = client
    install({"fatal_error": {"kind": "llm_transient", "message": "m", "retryable": True,
                             "reason": "rate_limited", "retry_after": 7}})
    r = c.post("/api/v1/clinical/analyze", json=BODY)
    assert r.status_code == 503 and r.headers["Retry-After"] == "7"
    assert r.json()["detail"]["reason"] == "rate_limited"


def test_http_503_without_upstream_hint_uses_default(client):
    c, install = client
    install({"fatal_error": {"kind": "llm_transient", "message": "m", "retryable": True}})
    r = c.post("/api/v1/clinical/analyze", json=BODY)
    assert r.headers["Retry-After"] == str(routes.get_settings().retry_after_default)


def test_http_quota_exhausted_503_has_no_retry_after(client):
    c, install = client
    install({"fatal_error": {"kind": "llm_unavailable", "message": "m", "retryable": False,
                             "reason": "quota_exhausted"}})
    r = c.post("/api/v1/clinical/analyze", json=BODY)
    assert r.status_code == 503 and "Retry-After" not in r.headers


def test_http_busy_sheds_load_with_retry_after_and_skips_pipeline(client):
    c, install = client
    pipe = install({"patient_info": {"name": "x"}})
    with routes.get_gate().slot():  # someone else holds the only permit
        r = c.post("/api/v1/clinical/analyze", json=BODY)
    assert r.status_code == 503 and r.json()["detail"]["kind"] == "server_busy"
    assert "Retry-After" in r.headers and pipe.calls == 0
    # permit freed -> next request goes through
    assert c.post("/api/v1/clinical/analyze", json=BODY).status_code == 200
    assert pipe.calls == 1


# ------------------------- permits from upstream limit ------------------------- #
from types import SimpleNamespace  # noqa: E402

from src.api.limiter import expected_load, suggest_permits  # noqa: E402


def test_permits_textbook_case_is_three_without_margin():
    # 60 RPM / 5 calls = 12 pipelines/min; x 15s per pipeline = 3 concurrent
    assert suggest_permits(60, 5, 15, safety=1.0) == 3


def test_permits_with_margin_and_replans_is_two():
    assert suggest_permits(60, 5.5, 15, safety=0.8) == 2


def test_permits_never_exceed_upstream_rpm():
    for rpm in (30, 60, 120, 600):
        for secs in (5, 15, 40):
            for calls in (5, 5.5, 7):
                n = suggest_permits(rpm, calls, secs, safety=0.8)
                _, upstream = expected_load(n, calls, secs)
                assert upstream <= rpm * 0.8 + 1e-9 or n == 1  # floor of 1 is the only allowed overshoot


def test_permits_split_across_instances():
    assert suggest_permits(60, 5, 15, safety=0.8, instances=1) == 2
    assert suggest_permits(60, 5, 15, safety=0.8, instances=3) == 1  # floor at 1


def test_slower_pipeline_needs_more_concurrency_to_use_same_rpm():
    assert suggest_permits(60, 5, 30, safety=1.0) == 6


def test_expected_load():
    per_min, rpm = expected_load(3, 5, 15)
    assert per_min == 12 and rpm == 60


@pytest.mark.parametrize("args", [(0, 5, 15), (60, 0, 15), (60, 5, 0)])
def test_permits_reject_nonpositive(args):
    with pytest.raises(ValueError):
        suggest_permits(*args)


def test_permits_reject_bad_safety_and_instances():
    with pytest.raises(ValueError):
        suggest_permits(60, 5, 15, safety=1.5)
    with pytest.raises(ValueError):
        suggest_permits(60, 5, 15, instances=0)


def _settings(**over):
    base = dict(max_concurrent_analyses=2, analyze_queue_timeout=0.1, retry_after_default=5,
                upstream_rpm_limit=0, calls_per_pipeline=5.5, pipeline_seconds=15.0,
                rpm_safety=0.8, service_instances=1, adaptive_concurrency=False,
                aimd_decrease_factor=0.5, aimd_increase_after=20, aimd_cooldown=10.0, aimd_jitter=0.0)
    base.update(over)
    return SimpleNamespace(**base)


def test_gate_uses_computed_permits_when_rpm_known(monkeypatch):
    monkeypatch.setattr(routes, "_gate", None)
    monkeypatch.setattr(routes, "get_settings", lambda: _settings(upstream_rpm_limit=60, max_concurrent_analyses=99))
    assert routes.get_gate().max_concurrent == 2  # computed, not the 99 fallback


def test_gate_falls_back_to_configured_permits_when_rpm_unknown(monkeypatch):
    monkeypatch.setattr(routes, "_gate", None)
    monkeypatch.setattr(routes, "get_settings", lambda: _settings(max_concurrent_analyses=3))
    assert routes.get_gate().max_concurrent == 3


def test_default_permits_do_not_exceed_60_rpm_example():
    from src.config.settings import Settings
    s = Settings(_env_file=None)
    _, upstream = expected_load(s.max_concurrent_analyses, s.calls_per_pipeline, s.pipeline_seconds)
    assert upstream <= 60  # the old default of 4 gave ~88 RPM
