"""Scripted-LLM fault injection for the clinical pipeline (no network, no real model).

What this evaluates: the *harness* (verification rules, bounded replanning, fail-fast, HITL
default-deny, tracing), run through the real LangGraph graph, the real Pydantic validation
and the real rule engine. What it does NOT evaluate: model quality. Every LLM reply is
scripted per case, so "the model proposed a conflicting plan" is an injected fault.
"""

from __future__ import annotations

import importlib
import json
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import openai

from src.observability.trace import TracedLLM

CANARY_NAME = "Zhang Wei"
CANARY_PHONE = "13800138000"
RAW_TEXT = (
    f"Patient {CANARY_NAME}, phone {CANARY_PHONE}, 45-year-old male with fever and productive "
    "cough for three days, right lower lobe infiltrate on chest X-ray."
)

_AGENT_MODULES = {
    "intake": "src.agents.intake_agent",
    "diagnosis": "src.agents.diagnosis_agent",
    "treatment": "src.agents.treatment_agent",
    "coding": "src.agents.coding_agent",
}


def status_error(code: int, body=None) -> openai.APIStatusError:
    resp = httpx.Response(code, request=httpx.Request("POST", "http://scripted"))
    return openai.APIStatusError(f"e{code}", response=resp, body=body)


class ScriptedLLM:
    """Returns/raises scripted items in order; the last item repeats (a stubborn model)."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def invoke(self, messages):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=item if isinstance(item, str) else json.dumps(item))


class SlowQuotaLLM(ScriptedLLM):
    """Adds provider-like behaviour for load tests: per-call latency and a hard in-flight cap.

    Above ``cap`` simultaneous calls the "provider" answers 429, which is what a real upstream
    does when a burst of requests is let through unthrottled. State is shared across agents.
    """

    delay = 0.0
    cap = 10**9
    _inflight = 0
    upstream_429 = 0
    peak = 0
    _lock = threading.Lock()

    @classmethod
    def configure(cls, delay: float, cap: int) -> None:
        cls.delay, cls.cap = delay, cap
        cls._inflight = cls.upstream_429 = cls.peak = 0

    def invoke(self, messages):
        cls = type(self)
        with cls._lock:
            cls._inflight += 1
            cls.peak = max(cls.peak, cls._inflight)
            over = cls._inflight > cls.cap
            if over:
                cls.upstream_429 += 1
        try:
            if over:
                raise status_error(429)
            time.sleep(cls.delay)
            return super().invoke(messages)
        finally:
            with cls._lock:
                cls._inflight -= 1


# ---------------------------- payload builders ---------------------------- #
def intake_json(current=(), allergies=()):
    return {
        "name": CANARY_NAME, "age": 45, "gender": "male",
        "chief_complaint": "fever and cough",
        "symptoms": [{"name": "fever"}, {"name": "cough"}],
        "exam_findings": ["Chest X-ray: right lower lobe infiltrate"],
        "current_medications": [{"name": n} for n in current],
        "allergies": [{"substance": a} for a in allergies],
    }


def diagnosis_json(hint="J18.9"):
    return {
        "primary_diagnosis": {"disease_name": "Pneumonia", "icd10_hint": hint, "confidence": 0.85,
                              "evidence": ["fever", "cough"], "reasoning": "scripted"},
        "differential_list": [], "recommended_tests": [], "clinical_notes": "",
        "knowledge_sources": [], "needs_more_info": False, "info_gaps": [],
    }


def plan_json(*generic, llm_interactions=None):
    return {
        "medications": [{"drug_name": g.upper(), "generic_name": g} for g in generic],
        "drug_interactions": llm_interactions or [],
        "warnings": [],
    }


def coding_json(primary, secondary=()):
    return {
        "primary_icd10": {"code": primary, "description": "scripted", "confidence": 0.9},
        "secondary_icd10_codes": [{"code": c} for c in secondary],
        "drg_group": {"drg_code": "999", "weight": 9.9},
    }


# ------------------------------- installation ------------------------------- #
@contextmanager
def scripted_agents(scripts: dict[str, list], *, verification: bool = True, factory=None):
    """Point each agent's ``get_chat_model`` at a ScriptedLLM (wrapped in the production TracedLLM).

    ``verification=False`` is the ablation arm "LLM only": the rule engine reports a clean
    bill of health, exactly like the original pipeline that trusted the model's self-report.
    """
    factory = factory or ScriptedLLM
    llms = {name: factory(scripts.get(name) or [{}]) for name in _AGENT_MODULES}
    mods = {name: importlib.import_module(path) for name, path in _AGENT_MODULES.items()}
    saved = {name: mod.get_chat_model for name, mod in mods.items()}
    saved_verify = (mods["treatment"].verify_treatment_plan, mods["coding"].verify_coding)
    for name, mod in mods.items():
        mod.get_chat_model = (lambda llm: lambda temperature=0.1: TracedLLM(llm))(llms[name])
    if not verification:
        mods["treatment"].verify_treatment_plan = lambda patient, plan: {
            "status": "clear", "blocking": False, "checked_drugs": [], "current_drugs": [],
            "ddi_findings": [], "allergy_findings": [], "llm_flagged_conflicts": [],
            "coverage_note": "verification disabled (ablation)",
        }
        mods["coding"].verify_coding = lambda coding, diagnosis: {
            **coding, "validation": {"status": "unchecked", "blocking": False, "issues": []},
        }
    try:
        yield llms
    finally:
        for name, mod in mods.items():
            mod.get_chat_model = saved[name]
        mods["treatment"].verify_treatment_plan, mods["coding"].verify_coding = saved_verify
