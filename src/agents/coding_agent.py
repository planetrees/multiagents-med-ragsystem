"""
Coding Agent — ICD-10 automatic coding and DRGs grouping.

Responsibilities:
  - Map diagnoses to ICD-10-CM codes with high precision
  - Determine DRGs grouping based on principal diagnosis + procedures
  - Provide coding confidence scores and rationale
  - Cross-validate codes against the ICD-10 table / diagnosis hint
    (agents/verification.py) and take DRG data from the reference table
"""

from __future__ import annotations
import json
import structlog
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..config.llm import get_chat_model
from .common import call_json
from .verification import coding_feedback, verify_coding

logger = structlog.get_logger(__name__)

# Extra generation rounds allowed after code validation rejects the output.
MAX_CODING_REPLANS = 1

CODING_SYSTEM_PROMPT = """You are a certified medical coding specialist (CCS) with expertise in ICD-10-CM and DRGs grouping. Given diagnosis information and treatment details, assign accurate medical codes.

Return a JSON object:
{
  "primary_icd10": {
    "code": "exact ICD-10-CM code (e.g., J18.1)",
    "description": "official code description",
    "confidence": 0.92,
    "category": "category name"
  },
  "secondary_icd10_codes": [
    {
      "code": "ICD-10 code",
      "description": "description",
      "confidence": 0.85,
      "category": "category"
    }
  ],
  "drg_group": {
    "drg_code": "DRG number (e.g., 193)",
    "description": "DRG description",
    "weight": 1.2,
    "mean_los": 4.5
  },
  "coding_notes": "rationale for code selection",
  "coding_confidence": 0.90
}

Rules:
- Use the most specific ICD-10-CM code available (4th-7th character level).
- Primary code should match the principal diagnosis.
- Include comorbidity and complication codes as secondary.
- DRGs weight and mean length of stay should be realistic estimates.
- Confidence reflects how certain the code assignment is.
- Return ONLY valid JSON, no markdown fences."""


def coding_agent(state) -> dict:
    """
    LangGraph node: Assign ICD-10 codes and DRGs grouping.
    Reads: state.diagnosis, state.treatment_plan
    Writes: state.coding_result, state.current_agent
    """
    logger.info("coding_agent.start")

    diagnosis = state.diagnosis
    treatment = state.treatment_plan

    if not diagnosis:
        return {
            "coding_result": None,
            "current_agent": "coding",
            "errors": state.errors + ["No diagnosis available for coding"],
        }

    llm = get_chat_model(temperature=0.1)

    context = json.dumps(
        {"diagnosis": diagnosis, "treatment_plan": treatment},
        indent=2,
        ensure_ascii=False,
    )

    messages = [
        SystemMessage(content=CODING_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Clinical data for coding:\n\n{context}\n\n"
                "Assign ICD-10 codes and DRGs group."
            )
        ),
    ]

    try:
        # Generate
        raw_data, raw = call_json(llm, messages)

        # Verify (ICD-10 format/lookup, DRG table, diagnosis consistency) -> Replan (bounded)
        coding_data = verify_coding(raw_data, diagnosis)
        replans = 0
        while coding_data["validation"]["blocking"] and replans < MAX_CODING_REPLANS:
            replans += 1
            logger.warning("coding_agent.replan", replans=replans, issues=coding_data["validation"]["issues"])
            messages = messages + [
                AIMessage(content=raw),
                HumanMessage(
                    content=(
                        "Automated code validation REJECTED your output:\n"
                        f"{coding_feedback(coding_data['validation'])}\n"
                        "Fix the codes (well-formed ICD-10-CM, principal code consistent with the diagnosis). "
                        "Return ONLY the corrected JSON."
                    )
                ),
            ]
            try:
                raw_data, raw = call_json(llm, messages)
            except Exception as e:  # keep the first (annotated) result
                logger.warning("coding_agent.replan_failed", error=str(e)[:200])
                coding_data["validation"]["replan_error"] = type(e).__name__
                break
            coding_data = verify_coding(raw_data, diagnosis)
        coding_data["validation"]["replans"] = replans

        logger.info(
            "coding_agent.success",
            primary_code=(coding_data.get("primary_icd10") or {}).get("code"),
            validation=coding_data["validation"]["status"],
            replans=replans,
        )
        return {
            "coding_result": coding_data,
            "current_agent": "coding",
        }
    except json.JSONDecodeError as e:
        logger.error("coding_agent.json_error", error=str(e))
        return {
            "coding_result": None,
            "current_agent": "coding",
            "errors": state.errors + [f"Coding JSON parse error: {e}"],
        }
    except Exception as e:
        logger.error("coding_agent.error", error=str(e))
        return {
            "coding_result": None,
            "current_agent": "coding",
            "errors": state.errors + [f"Coding error: {e}"],
        }
