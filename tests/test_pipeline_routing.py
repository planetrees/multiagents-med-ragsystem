"""Offline tests for diagnosis routing (empty intake loop removed in Q14)."""

from src.graph.clinical_pipeline import (
    MAX_DIAGNOSIS_ROUNDS,
    _route_after_diagnosis,
    _route_after_intake,
)
from src.graph.state import ClinicalState


def test_ready_goes_to_treatment():
    s = ClinicalState(diagnosis={"primary_diagnosis": {"disease_name": "x"}}, diagnosis_rounds=1)
    assert _route_after_diagnosis(s) == "treatment"


def test_needs_more_info_no_longer_loops_to_intake():
    # Same raw_input cannot converge; flag is annotation only (future HITL).
    s = ClinicalState(
        needs_more_info=True,
        diagnosis_rounds=1,
        diagnosis={"primary_diagnosis": {"disease_name": "x"}, "info_gaps": ["age"]},
    )
    assert _route_after_diagnosis(s) == "treatment"


def test_fatal_or_empty_diagnosis_ends():
    assert _route_after_diagnosis(ClinicalState(diagnosis=None)) == "end"
    assert _route_after_diagnosis(
        ClinicalState(diagnosis={"x": 1}, fatal_error={"kind": "llm_unavailable"})
    ) == "end"


def test_intake_fatal_still_ends():
    assert _route_after_intake(ClinicalState(patient_info=None)) == "end"
    assert _route_after_intake(ClinicalState(patient_info={"name": "a"})) == "diagnosis"


def test_max_diagnosis_rounds_constant_kept_for_future_hitl():
    assert MAX_DIAGNOSIS_ROUNDS >= 1
