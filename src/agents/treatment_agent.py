"""
Treatment Agent — Evidence-based treatment recommendation.

Responsibilities:
  - Generate treatment plan based on confirmed diagnosis
  - Check drug-drug interactions (DDI) with the deterministic rule engine
    (agents/verification.py), not just by asking the LLM; replan once on failure
  - Verify contraindications against patient allergies
  - Provide non-pharmacological treatment suggestions
  - Include evidence references for each recommendation
"""

from __future__ import annotations
import json
import structlog
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..config.llm import get_chat_model
from .common import call_json
from .verification import treatment_feedback, verify_treatment_plan

logger = structlog.get_logger(__name__)

# Extra generation rounds allowed after the rule engine rejects a plan.
MAX_SAFETY_REPLANS = 1

TREATMENT_SYSTEM_PROMPT = """You are an expert clinical pharmacologist and treatment specialist. Given a patient's diagnosis and clinical data, provide a comprehensive, evidence-based treatment plan.

Return a JSON object:
{
  "diagnosis_addressed": "the primary diagnosis being treated",
  "medications": [
    {
      "drug_name": "brand name",
      "generic_name": "generic name",
      "dosage": "e.g., 500mg",
      "route": "oral|iv|im|topical|etc",
      "frequency": "e.g., twice daily",
      "duration": "e.g., 7 days",
      "contraindications": ["list any relevant"],
      "side_effects": ["common side effects"]
    }
  ],
  "drug_interactions": [
    {
      "drug_a": "drug 1",
      "drug_b": "drug 2 (can be current medication)",
      "severity": "none|minor|moderate|major|contraindicated",
      "description": "interaction details",
      "recommendation": "what to do"
    }
  ],
  "non_drug_treatments": ["physical therapy", "dietary changes", "etc."],
  "lifestyle_recommendations": ["exercise", "sleep hygiene", "etc."],
  "follow_up_plan": "when and what to check",
  "warnings": ["critical warnings for this treatment"],
  "evidence_references": ["guideline or study reference"]
}

Rules:
- ALWAYS check the patient's current medications for interactions.
- ALWAYS check allergies before recommending any drug.
- Flag any major or contraindicated interactions prominently.
- Provide at least one non-drug treatment option.
- Return ONLY valid JSON, no markdown fences."""


def treatment_agent(state) -> dict:
    """
    LangGraph node: Generate treatment plan.
    Reads: state.patient_info, state.diagnosis
    Writes: state.treatment_plan, state.current_agent
    """
    logger.info("treatment_agent.start")

    diagnosis = state.diagnosis
    patient_info = state.patient_info

    if not diagnosis:
        return {
            "treatment_plan": None,
            "current_agent": "treatment",
            "errors": state.errors + ["No diagnosis available for treatment planning"],
        }

    llm = get_chat_model(temperature=0.2)

    context = json.dumps(
        {"patient_info": patient_info, "diagnosis": diagnosis},
        indent=2,
        ensure_ascii=False,
    )

    messages = [
        SystemMessage(content=TREATMENT_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Clinical context:\n\n{context}\n\n"
                "Provide a comprehensive treatment plan with drug interaction checks."
            )
        ),
    ]

    try:
        # Generate
        treatment_data, raw = call_json(llm, messages)

        # Verify (deterministic rules) -> Replan (bounded) -> annotate
        review = verify_treatment_plan(patient_info, treatment_data)
        replans = 0
        while review["blocking"] and replans < MAX_SAFETY_REPLANS:
            replans += 1
            logger.warning("treatment_agent.safety_replan", replans=replans, status=review["status"])
            messages = messages + [
                AIMessage(content=raw),
                HumanMessage(
                    content=(
                        "Automated safety check REJECTED this plan:\n"
                        f"{treatment_feedback(review)}\n"
                        "Revise the plan: choose a safer alternative, or if no alternative exists keep the "
                        "drug but state the risk and monitoring in `warnings`. Return ONLY the corrected JSON."
                    )
                ),
            ]
            try:
                treatment_data, raw = call_json(llm, messages)
            except Exception as e:  # keep the first plan; never lose it because replan failed
                logger.warning("treatment_agent.replan_failed", error=str(e)[:200])
                review["replan_error"] = type(e).__name__
                break
            review = verify_treatment_plan(patient_info, treatment_data)
        review["replans"] = replans
        if review["blocking"]:
            warnings = treatment_data.get("warnings")
            if not isinstance(warnings, list):
                warnings = []
            warnings.insert(0, "SAFETY REVIEW REQUIRED: rule engine found a major/contraindicated "
                               "conflict that was not resolved; clinician must confirm before use.")
            treatment_data["warnings"] = warnings
        treatment_data["safety_review"] = review

        logger.info(
            "treatment_agent.success",
            medications_count=len(treatment_data.get("medications", [])),
            safety_status=review["status"],
            replans=replans,
        )
        return {
            "treatment_plan": treatment_data,
            "current_agent": "treatment",
        }
    except json.JSONDecodeError as e:
        logger.error("treatment_agent.json_error", error=str(e))
        return {
            "treatment_plan": None,
            "current_agent": "treatment",
            "errors": state.errors + [f"Treatment JSON parse error: {e}"],
        }
    except Exception as e:
        logger.error("treatment_agent.error", error=str(e))
        return {
            "treatment_plan": None,
            "current_agent": "treatment",
            "errors": state.errors + [f"Treatment error: {e}"],
        }
