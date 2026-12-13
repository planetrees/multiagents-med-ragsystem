"""Offline tests: DDI/ICD-10 verification layer + Treatment/Coding Generate->Verify->Replan."""

import importlib
import json
from types import SimpleNamespace

import pytest

from src.agents.verification import verify_coding, verify_treatment_plan
from src.graph.state import ClinicalState

treatment_mod = importlib.import_module("src.agents.treatment_agent")
coding_mod = importlib.import_module("src.agents.coding_agent")


def plan(*generic, llm_interactions=None):
    return {
        "medications": [{"drug_name": g.upper(), "generic_name": g} for g in generic],
        "drug_interactions": llm_interactions or [],
    }


def patient(current=(), allergies=()):
    return {
        "current_medications": [{"name": n} for n in current],
        "allergies": [{"substance": a} for a in allergies],
    }


# ------------------------------ DDI / allergy ------------------------------ #
def test_qt_pair_inside_plan_is_blocking():
    r = verify_treatment_plan(patient(), plan("levofloxacin", "azithromycin"))
    assert r["blocking"] and r["status"] == "needs_review"
    assert r["ddi_findings"][0]["severity"] == "major"


def test_new_drug_vs_current_medication():
    r = verify_treatment_plan(patient(current=["amiodarone"]), plan("simvastatin"))
    assert r["blocking"]


def test_drug_class_mapping_ibuprofen_vs_lithium():
    r = verify_treatment_plan(patient(current=["lithium"]), plan("ibuprofen"))
    assert r["blocking"]


def test_allergy_cross_reactivity_blocks():
    r = verify_treatment_plan(patient(allergies=["penicillin"]), plan("amoxicillin"))
    assert r["blocking"] and r["allergy_findings"][0]["severity"] == "major"


def test_llm_self_reported_conflict_is_not_ignored():
    # Q05 bad case: model flagged a conflict itself but the pipeline shipped it anyway.
    r = verify_treatment_plan(
        patient(), plan("drugx", llm_interactions=[{"drug_a": "drugx", "drug_b": "y", "severity": "Major"}])
    )
    assert r["blocking"] and r["llm_flagged_conflicts"]


def test_moderate_only_is_warning_not_blocking():
    r = verify_treatment_plan(patient(), plan("ciprofloxacin", "antacid"))
    assert r["status"] == "warning" and not r["blocking"]


def test_clear_means_no_rule_hit_and_says_so():
    r = verify_treatment_plan(patient(), plan("acetaminophen"))
    assert r["status"] == "clear" and "not clinical safety" in r["coverage_note"]


def test_missing_patient_and_garbage_medications_do_not_crash():
    r = verify_treatment_plan(None, {"medications": [None, "x", {"drug_name": ""}]})
    assert r["status"] == "clear"


# ------------------------------ ICD-10 / DRG ------------------------------ #
def coding(primary, secondary=(), drg=None):
    return {
        "primary_icd10": {"code": primary, "description": "llm wording", "confidence": 0.9},
        "secondary_icd10_codes": [{"code": c} for c in secondary],
        "drg_group": drg or {"drg_code": "999", "weight": 9.9},
    }


def dx(hint):
    return {"primary_diagnosis": {"disease_name": "pneumonia", "icd10_hint": hint}}


def test_known_code_gets_official_description_and_table_drg():
    out = verify_coding(coding("j18.1"), dx("J18.1"))  # lower-case input normalised
    assert out["primary_icd10"]["code"] == "J18.1"
    assert out["primary_icd10"]["validation"] == "verified"
    assert out["primary_icd10"]["llm_description"] == "llm wording"
    assert out["drg_group"]["drg_code"] == "193" and out["llm_drg_estimate"]["drg_code"] == "999"
    assert out["validation"]["status"] == "verified"
    assert out["validation"]["diagnosis_hint_match"] == "exact"


@pytest.mark.parametrize("bad", ["J18.99999", "XYZ", "", "18.1", None])
def test_malformed_code_is_blocking(bad):
    out = verify_coding(coding(bad), dx(None))
    assert out["validation"]["blocking"] and out["validation"]["status"] == "invalid"


def test_well_formed_but_unknown_code_is_unverified_not_invalid():
    out = verify_coding(coding("J15.0"), dx("J15.0"))
    assert out["primary_icd10"]["validation"] == "unverified_not_in_local_db"
    assert not out["validation"]["blocking"] and out["validation"]["status"] == "partial"
    assert out["validation"]["drg_source"] == "llm_estimate"  # no table row -> keep LLM, but labelled


def test_category_mismatch_with_diagnosis_is_blocking():
    out = verify_coding(coding("I10"), dx("J18.9"))
    assert out["validation"]["blocking"] and out["validation"]["diagnosis_hint_match"] == "category_mismatch"


def test_subcode_drift_is_reported_but_not_blocking():
    out = verify_coding(coding("J18.1"), dx("J18.9"))  # the J18.1 vs J18.9 case from Q05
    assert not out["validation"]["blocking"]
    assert out["validation"]["diagnosis_hint_match"] == "subcode_differs"


def test_input_is_not_mutated():
    src = coding("J18.1")
    snapshot = json.dumps(src, sort_keys=True)
    verify_coding(src, dx("J18.1"))
    assert json.dumps(src, sort_keys=True) == snapshot


# ------------------- agents: Generate -> Verify -> Replan ------------------- #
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


def run_treatment(monkeypatch, script):
    llm = ScriptedLLM(script)
    monkeypatch.setattr(treatment_mod, "get_chat_model", lambda temperature=0.2: llm)
    state = ClinicalState(patient_info=patient(), diagnosis={"primary_diagnosis": {"disease_name": "pneumonia"}})
    return treatment_mod.treatment_agent(state), llm


def test_treatment_replan_resolves_conflict(monkeypatch):
    out, llm = run_treatment(monkeypatch, [plan("levofloxacin", "azithromycin"), plan("levofloxacin", "doxycycline")])
    sr = out["treatment_plan"]["safety_review"]
    assert llm.calls == 2 and sr["replans"] == 1 and sr["status"] == "clear"
    feedback = llm.seen[1][-1].content
    assert "levofloxacin" in feedback and "azithromycin" in feedback  # concrete, not generic


def test_treatment_stubborn_llm_terminates_and_flags(monkeypatch):
    out, llm = run_treatment(monkeypatch, [plan("levofloxacin", "azithromycin")])  # always same plan
    sr = out["treatment_plan"]["safety_review"]
    assert llm.calls == 1 + treatment_mod.MAX_SAFETY_REPLANS
    assert sr["status"] == "needs_review"
    assert out["treatment_plan"]["warnings"][0].startswith("SAFETY REVIEW REQUIRED")


def test_treatment_replan_failure_keeps_first_plan(monkeypatch):
    out, _ = run_treatment(monkeypatch, [plan("levofloxacin", "azithromycin"), RuntimeError("boom")])
    tp = out["treatment_plan"]
    assert tp["medications"] and tp["safety_review"]["replan_error"] == "RuntimeError"
    assert tp["safety_review"]["status"] == "needs_review"


def test_treatment_clean_plan_single_call(monkeypatch):
    out, llm = run_treatment(monkeypatch, [plan("acetaminophen")])
    assert llm.calls == 1 and out["treatment_plan"]["safety_review"]["replans"] == 0


def run_coding(monkeypatch, script, hint="J18.1"):
    llm = ScriptedLLM(script)
    monkeypatch.setattr(coding_mod, "get_chat_model", lambda temperature=0.1: llm)
    state = ClinicalState(diagnosis=dx(hint), treatment_plan={})
    return coding_mod.coding_agent(state), llm


def test_coding_replan_fixes_malformed_code(monkeypatch):
    out, llm = run_coding(monkeypatch, [coding("J18.99999"), coding("J18.1")])
    cr = out["coding_result"]
    assert llm.calls == 2 and cr["primary_icd10"]["code"] == "J18.1"
    assert cr["validation"]["status"] == "verified" and cr["validation"]["replans"] == 1


def test_coding_stubborn_llm_terminates_marked_invalid(monkeypatch):
    out, llm = run_coding(monkeypatch, [coding("NOPE")])
    assert llm.calls == 1 + coding_mod.MAX_CODING_REPLANS
    assert out["coding_result"]["validation"]["status"] == "invalid"
