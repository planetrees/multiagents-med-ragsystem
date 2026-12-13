"""Offline tests for Intake hardening (fake LLM, no network)."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import importlib

from src.config.llm_errors import classify_llm_error
from src.graph.clinical_pipeline import _route_after_intake
from src.graph.state import ClinicalState
from src.models.patient import PatientInfo

# `src.agents.__init__` re-exports the function under the same name as the module.
intake_mod = importlib.import_module("src.agents.intake_agent")

GOOD = {
    "name": None,
    "age": None,
    "gender": None,
    "chief_complaint": "cough",
    "symptoms": [],
    "exam_findings": ["Chest X-ray: right lower lobe infiltrate"],
}


def _status_error(code):
    req = httpx.Request("POST", "http://fake")
    return openai.APIStatusError(f"e{code}", response=httpx.Response(code, request=req), body=None)


class ScriptedLLM:
    """Returns/raises the scripted items in order and counts calls."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def invoke(self, messages):
        item = self.script[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=item)


def _run(monkeypatch, script, raw="some narrative text"):
    llm = ScriptedLLM(script)
    monkeypatch.setattr(intake_mod, "get_chat_model", lambda temperature=0.1: llm)
    return intake_mod.intake_agent(ClinicalState(raw_input=raw)), llm


# ---- Gap: age must not be fabricated; missing fields are recorded by code ----
def test_missing_age_stays_none_and_is_reported(monkeypatch):
    out, _ = _run(monkeypatch, [json.dumps(GOOD)])
    p = out["patient_info"]
    assert p["age"] is None and p["name"] == "Unknown" and p["gender"] == "unknown"
    assert {"age", "gender", "symptoms", "vital_signs"} <= set(p["missing_fields"])
    assert "fatal_error" not in out


# ---- Gap: Context Loss — exam findings survive structuring ----
def test_exam_findings_preserved(monkeypatch):
    out, _ = _run(monkeypatch, [json.dumps(GOOD)])
    assert out["patient_info"]["exam_findings"] == ["Chest X-ray: right lower lobe infiltrate"]


def test_prompt_forbids_guessing_and_asks_for_findings():
    assert "NEVER guess" in intake_mod.INTAKE_SYSTEM_PROMPT
    assert "exam_findings" in intake_mod.INTAKE_SYSTEM_PROMPT
    assert "estimate from context" not in intake_mod.INTAKE_SYSTEM_PROMPT


# ---- Gap: error tiering — 402/401/403 fail fast, no retry ----
@pytest.mark.parametrize("code", [401, 402, 403, 404])
def test_fatal_status_fails_fast_without_retry(monkeypatch, code):
    out, llm = _run(monkeypatch, [_status_error(code)])
    assert llm.calls == 1
    assert out["fatal_error"]["kind"] == "llm_unavailable"
    assert out["fatal_error"]["retryable"] is False
    assert out["patient_info"] is None


@pytest.mark.parametrize("code", [429, 500, 503])
def test_transient_status_is_retryable(monkeypatch, code):
    out, llm = _run(monkeypatch, [_status_error(code)])
    assert out["fatal_error"]["kind"] == "llm_transient"
    assert out["fatal_error"]["retryable"] is True


def test_classifier():
    assert classify_llm_error(_status_error(402)) == "fatal"
    assert classify_llm_error(_status_error(429)) == "transient"
    assert classify_llm_error(ValueError("x")) == "unknown"


# ---- Gap: bad JSON gets one repair round, then stops ----
def test_json_repaired_on_second_attempt(monkeypatch):
    out, llm = _run(monkeypatch, ["Sure! here you go: not json", "```json\n" + json.dumps(GOOD) + "\n```"])
    assert llm.calls == 2
    assert out["patient_info"]["chief_complaint"] == "cough"


def test_bad_output_stops_after_repair_budget(monkeypatch):
    out, llm = _run(monkeypatch, ["nope", "still nope", "never reached"])
    assert llm.calls == intake_mod.MAX_PARSE_REPAIRS + 1
    assert out["fatal_error"]["kind"] == "llm_bad_output"


def test_schema_error_message_does_not_leak_values(monkeypatch):
    bad = dict(GOOD, age=999, name="Zhang San secret")
    out, _ = _run(monkeypatch, [json.dumps(bad), json.dumps(bad)])
    msg = out["fatal_error"]["message"]
    assert "age" in msg and "Zhang San" not in msg and "999" not in msg


def test_empty_input_does_not_call_llm(monkeypatch):
    out, llm = _run(monkeypatch, [], raw="   ")
    assert llm.calls == 0 and out["fatal_error"]["kind"] == "empty_input"


# ---- Routing: fatal intake ends the graph ----
def test_route_after_intake():
    assert _route_after_intake(ClinicalState(patient_info={"name": "x"})) == "diagnosis"
    assert _route_after_intake(ClinicalState(patient_info=None)) == "end"
    assert _route_after_intake(ClinicalState(patient_info={"a": 1}, fatal_error={"kind": "k"})) == "end"


def test_patientinfo_roundtrip():
    assert PatientInfo(chief_complaint="x").age is None
