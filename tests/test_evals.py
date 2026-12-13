"""The eval harnesses are tests too: their headline invariants must not silently regress."""

import pytest
import structlog

from evals import clinical_eval, rag_eval
from evals.rag_templates import DEV, HELDOUT
from src.services.medical_kg import MedicalKG, resolve_kg_path


@pytest.fixture(scope="module")
def clinical_report(tmp_path_factory):
    try:
        return clinical_eval.main(tmp_path_factory.mktemp("clinical"))
    finally:
        structlog.reset_defaults()


def test_clinical_eval_headline_invariants(clinical_report):
    a, b, c = (clinical_report["arms"][k] for k in ("A_llm_only", "B_rules_replan", "C_full_harness"))
    assert clinical_report["n_cases"] == 75
    # without a harness every covered conflict and every coding defect sails through
    assert a["covered_conflicts"]["buckets"].get("silent_pass") == a["covered_conflicts"]["n"] > 0
    assert a["coding_defects"]["buckets"].get("silent_pass") == a["coding_defects"]["n"] > 0
    # with it none do
    for arm in (b, c):
        assert arm["covered_conflicts"]["buckets"].get("silent_pass", 0) == 0
        assert arm["coding_defects"]["buckets"].get("silent_pass", 0) == 0
        assert arm["no_conflict"]["buckets"].get("false_block", 0) == 0
        assert arm["no_conflict"]["buckets"].get("calls_mismatch", 0) == 0
    # HITL: only arm C pauses for a human, and it stops the stubborn conflicts
    assert c["covered_conflicts"]["buckets"].get("flagged_auto_continued", 0) == 0
    assert b["covered_conflicts"]["buckets"].get("flagged_auto_continued", 0) > 0
    # honesty: conflicts outside the rule subset are NOT caught, and the eval says so
    assert c["uncovered_conflicts"]["buckets"].get("silent_pass") == c["uncovered_conflicts"]["n"] > 0
    # every upstream failure class terminated with the right status / retry hint / call count
    assert c["fail_fast"]["buckets"] == {"fatal_ok": c["fail_fast"]["n"]}
    assert c["trace_complete"] == f"{c['n_cases']}/{c['n_cases']}"
    assert all(arm["phi_canary_leaks_in_logs_and_traces"] == 0 for arm in (a, b, c))


@pytest.fixture(scope="module")
def real_kg():
    try:
        base = MedicalKG.load(resolve_kg_path())
    except FileNotFoundError:
        pytest.skip("full medical.json not available")
    if base.disease_count < 1000:
        pytest.skip("only the bundled demo KG is present")
    return base


def test_rag_eval_metric_helpers_on_toy_data():
    got = rag_eval._rank_metrics([(["a", "b"], "a"), (["x", "a"], "a"), (["x", "y"], "a")])
    assert got["hit@1"] == round(1 / 3, 4) and got["hit@8"] == round(2 / 3, 4)
    assert got["mrr@8"] == round((1 + 0.5 + 0) / 3, 4)
    assert rag_eval._classify({"entity": None}, "肺炎", "疾病的症状") == "refused"
    wrong = {"entity": {"type": "疾病", "name": "肺炎"}, "hits": [{"relation": "疾病简介", "found": True}]}
    assert rag_eval._classify(wrong, "肺炎", "疾病的症状") == "wrong_field"


def test_rag_guard_beats_legacy_on_frozen_heldout_phrasings(real_kg, monkeypatch):
    monkeypatch.setattr(rag_eval, "N_DISEASES", 150)
    kgs = rag_eval.build_arms(real_kg)
    held = rag_eval.field_qa({k: kgs[k] for k in ("legacy", "full")}, HELDOUT)
    assert held["legacy"]["silent_error"] > 0.5            # the old router answers the wrong field most of the time
    assert held["full"]["silent_error"] < 0.01             # the new one refuses instead of guessing
    assert held["full"]["correct"] > held["legacy"]["correct"] + 0.3
    dev = rag_eval.field_qa({k: kgs[k] for k in ("legacy", "full")}, DEV)
    assert dev["full"]["correct"] > 0.99                   # tuned-on set: reported separately, never as generalisation
    na = rag_eval.no_answer(kgs)
    assert na["legacy"]["false_accept_rate"] > 0.2 and na["full"]["false_accept_rate"] < 0.06


def test_hybrid_retrieval_beats_legacy_on_multi_symptom_reverse_lookup(real_kg):
    kgs = rag_eval.build_arms(real_kg)
    rows = rag_eval._synthetic_reverse(kgs["full"], 3, 120, __import__("random").Random(3))
    legacy, full = kgs["legacy"], kgs["full"]

    def hit8(kg):
        got = 0
        for question, gold, _ in rows:
            r = kg.answer(question)
            vals = r["hits"][0]["values"] if r["hits"] and r["hits"][0]["relation"].startswith("症状") else []
            got += gold in vals[:8]
        return got / len(rows)

    assert hit8(full) > 0.9 and hit8(full) > hit8(legacy) + 0.5
