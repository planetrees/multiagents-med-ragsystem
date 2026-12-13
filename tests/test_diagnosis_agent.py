"""Offline tests for Diagnosis hardening + GraphRAG grounding (fake LLM, no network)."""

import importlib
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from src.agents.diagnosis_agent import parse_diagnosis, retrieve_kg_candidates
from src.graph.clinical_pipeline import _route_after_diagnosis, build_clinical_pipeline
from src.graph.state import ClinicalState
from src.services.graphrag_service import get_graphrag_service

diagnosis_mod = importlib.import_module("src.agents.diagnosis_agent")


GOOD = {
    "primary_diagnosis": {
        "disease_name": "Pneumonia",
        "icd10_hint": "J18.9",
        "confidence": 0.85,
        "evidence": ["fever", "cough"],
        "reasoning": "classic CAP",
    },
    "differential_list": [
        {"disease_name": "Influenza", "icd10_hint": "J11.1", "confidence": 0.5, "evidence": ["fever"], "reasoning": "viral"},
        {"disease_name": "COVID-19", "icd10_hint": "U07.1", "confidence": 0.4, "evidence": ["fever"], "reasoning": "overlap"},
    ],
    "recommended_tests": ["chest X-ray"],
    "clinical_notes": "ok",
    "knowledge_sources": ["guideline"],
    "needs_more_info": False,
    "info_gaps": [],
}


def status_error(code):
    req = httpx.Request("POST", "http://fake")
    return openai.APIStatusError(f"e{code}", response=httpx.Response(code, request=req), body=None)


class ScriptedLLM:
    def __init__(self, script):
        self.script, self.calls, self.seen = list(script), 0, []

    def invoke(self, messages):
        self.seen.append(messages)
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=json.dumps(item) if not isinstance(item, str) else item)


def patient(**over):
    base = {
        "name": "Unknown", "age": 45, "gender": "male",
        "chief_complaint": "fever and cough",
        "symptoms": [{"name": "fever"}, {"name": "cough"}],
        "exam_findings": ["Chest X-ray: right lower lobe infiltrate"],
        "missing_fields": [],
    }
    base.update(over)
    return base


def run(monkeypatch, script, info="__default__"):
    llm = ScriptedLLM(script)
    monkeypatch.setattr(diagnosis_mod, "get_chat_model", lambda temperature=0.2: llm)
    pi = patient() if info == "__default__" else info
    out = diagnosis_mod.diagnosis_agent(ClinicalState(patient_info=pi))
    return out, llm


# ---- GraphRAG retrieval ----
def test_kg_retrieval_ranks_pneumonia_for_fever_cough():
    hits = retrieve_kg_candidates(patient())
    diseases = [h["disease"] for h in hits]
    assert "Pneumonia" in diseases
    assert hits[0]["symptom_match_count"] >= hits[-1]["symptom_match_count"]


def test_kg_retrieval_matches_fuzzy_and_chinese():
    hits = retrieve_kg_candidates(patient(
        symptoms=[{"name": "高热"}, {"name": "咳嗽"}, {"name": "上腹痛"}],
        chief_complaint="反复上腹痛",
        exam_findings=[],
    ))
    diseases = {h["disease"] for h in hits}
    assert "Pneumonia" in diseases or "Influenza" in diseases  # fever+cough
    assert "Peptic Ulcer" in diseases or "Appendicitis" in diseases  # abdominal_pain


def test_graphrag_service_offline_never_uses_neo4j_by_default():
    assert get_graphrag_service().use_neo4j is False


# ---- agent: grounding + annotation ----
def test_prompt_includes_kg_candidates(monkeypatch):
    out, llm = run(monkeypatch, [GOOD])
    human = llm.seen[0][1].content
    assert "Knowledge-graph candidates" in human and "Pneumonia" in human
    assert out["diagnosis"]["knowledge_graph_mode"] == "offline_map"
    assert out["diagnosis"]["knowledge_graph_hits"]
    assert out["needs_more_info"] is False


def test_intake_missing_fields_become_info_gaps(monkeypatch):
    out, _ = run(monkeypatch, [GOOD], info=patient(missing_fields=["age", "vital_signs"]))
    gaps = out["diagnosis"]["info_gaps"]
    assert "intake_missing:age" in gaps and "intake_missing:vital_signs" in gaps
    assert out["needs_more_info"] is True  # annotated
    # but routing must NOT loop back to intake
    assert _route_after_diagnosis(ClinicalState(
        diagnosis=out["diagnosis"], needs_more_info=True, diagnosis_rounds=1
    )) == "treatment"


def test_model_needs_more_info_without_gaps_gets_default_gap(monkeypatch):
    payload = dict(GOOD, needs_more_info=True, info_gaps=[])
    out, _ = run(monkeypatch, [payload])
    assert out["needs_more_info"] is True
    assert out["diagnosis"]["info_gaps"]


def test_schema_validation_rejects_confidence_out_of_range(monkeypatch):
    bad = json.loads(json.dumps(GOOD))
    bad["primary_diagnosis"]["confidence"] = 1.5
    out, llm = run(monkeypatch, [bad, bad])
    assert out["fatal_error"]["kind"] == "llm_bad_output"
    assert llm.calls == 1 + diagnosis_mod.MAX_PARSE_REPAIRS


def test_json_repaired_on_second_attempt(monkeypatch):
    out, llm = run(monkeypatch, ["not json", GOOD])
    assert llm.calls == 2 and out["diagnosis"]["primary_diagnosis"]["disease_name"] == "Pneumonia"


def test_402_fails_fast(monkeypatch):
    out, llm = run(monkeypatch, [status_error(402)])
    assert llm.calls == 1 and out["fatal_error"]["kind"] == "llm_unavailable"
    assert out["fatal_error"]["reason"] == "quota_exhausted"


def test_empty_patient_info_fails_fast_not_loops(monkeypatch):
    out, llm = run(monkeypatch, [GOOD], info=None)
    assert llm.calls == 0 and out["fatal_error"]["kind"] == "empty_input"
    assert out["needs_more_info"] is False


def test_parse_diagnosis_helper():
    data, needs, gaps = parse_diagnosis(dict(GOOD, needs_more_info=True, info_gaps=["labs"]))
    assert needs and gaps == ["labs"] and data["primary_diagnosis"]["disease_name"] == "Pneumonia"


def test_pipeline_skips_treatment_on_diagnosis_fatal(monkeypatch):
    """Graph ends after diagnosis when fatal_error is set (no treatment LLM call)."""
    intake_mod = importlib.import_module("src.agents.intake_agent")
    import src.graph.clinical_pipeline as cp

    class Boom:
        def invoke(self, messages):
            raise status_error(403)

    monkeypatch.setattr(intake_mod, "get_chat_model", lambda temperature=0.1: ScriptedLLM([{
        "name": "Unknown", "age": 45, "gender": "male", "chief_complaint": "cough",
        "symptoms": [{"name": "cough"}], "exam_findings": [],
    }]))
    monkeypatch.setattr(diagnosis_mod, "get_chat_model", lambda temperature=0.2: Boom())
    calls = {"treatment": 0}

    def wrapped(state):
        calls["treatment"] += 1
        return {"treatment_plan": {"medications": []}, "current_agent": "treatment"}

    monkeypatch.setattr(cp, "intake_agent", intake_mod.intake_agent)
    monkeypatch.setattr(cp, "diagnosis_agent", diagnosis_mod.diagnosis_agent)
    monkeypatch.setattr(cp, "treatment_agent", wrapped)
    pipe = cp.build_clinical_pipeline()
    out = pipe.invoke({"raw_input": "45-year-old with cough for three days"},
                      config={"configurable": {"thread_id": "diag-fatal"}})
    assert out.get("fatal_error") and calls["treatment"] == 0
    assert out.get("treatment_plan") is None
