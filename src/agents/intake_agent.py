"""
Intake Agent — Patient information collection and structuring.

Responsibilities:
  - Parse raw patient description into structured PatientInfo
  - Extract chief complaint, symptoms, medical history, imaging/exam findings
  - Record which key fields the narrative did NOT provide (never guess them)
  - Fail fast, with a classified error, when no usable PatientInfo can be built
"""

from __future__ import annotations
import json
import re
import structlog
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from ..config.llm import get_chat_model
from ..config.llm_errors import (
    classify_llm_error,
    failure_reason,
    retry_after_seconds,
    short_error,
)
from ..models.patient import PatientInfo

logger = structlog.get_logger(__name__)

# Extra attempts after the first one, only for malformed JSON / schema errors.
MAX_PARSE_REPAIRS = 1

INTAKE_SYSTEM_PROMPT = """You are an expert medical intake specialist. Your job is to extract structured patient information from the provided clinical narrative.

Extract the following fields as a JSON object:
{
  "name": "patient name or 'Unknown'",
  "age": <integer or null>,
  "gender": "male|female|other|unknown",
  "chief_complaint": "main reason for visit",
  "symptoms": [
    {"name": "symptom name", "duration_days": <int or null>, "severity": "mild|moderate|severe|critical", "description": "details"}
  ],
  "exam_findings": ["imaging, physical-exam or other findings quoted from the text, e.g. 'Chest X-ray: right lower lobe infiltrate'"],
  "medical_history": ["list of past conditions"],
  "family_history": ["list of family conditions"],
  "allergies": [
    {"substance": "name", "reaction": "description", "severity": "mild|moderate|severe"}
  ],
  "current_medications": [
    {"name": "drug name", "dosage": "dose", "frequency": "how often"}
  ],
  "vital_signs": {
    "temperature": <float or null>,
    "heart_rate": <int or null>,
    "blood_pressure_systolic": <int or null>,
    "blood_pressure_diastolic": <int or null>,
    "respiratory_rate": <int or null>,
    "oxygen_saturation": <float or null>
  },
  "lab_results": [
    {"test_name": "name", "value": "result", "unit": "unit", "reference_range": "range", "is_abnormal": true/false}
  ]
}

Rules:
- Extract only what the text states. NEVER guess or estimate: use null (or an empty list) for anything not mentioned, especially age and vital signs.
- Every imaging result, physical-exam finding and test conclusion in the text must appear in exam_findings or lab_results; do not drop any.
- Always identify the chief complaint even if not explicitly stated.
- Return ONLY valid JSON, no markdown fences."""


def extract_json_text(content: str) -> str:
    """Return the JSON object text inside an LLM reply (fences/prose tolerated)."""
    content = (content or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
    if fenced:
        content = fenced.group(1).strip()
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        content = content[start : end + 1]
    return content


def compute_missing_fields(patient: PatientInfo) -> list[str]:
    """Deterministic completeness check (done in code, not asked of the LLM)."""
    missing = []
    if patient.age is None:
        missing.append("age")
    if patient.gender.value == "unknown":
        missing.append("gender")
    if not patient.symptoms:
        missing.append("symptoms")
    if patient.vital_signs is None:
        missing.append("vital_signs")
    return missing


def parse_patient(content: str) -> PatientInfo:
    """LLM text -> validated PatientInfo. Raises JSONDecodeError/ValidationError/TypeError."""
    data = json.loads(extract_json_text(content))
    patient = PatientInfo(**data)
    patient.missing_fields = compute_missing_fields(patient)
    return patient


def _summarize_validation_error(e: ValidationError) -> str:
    # e.errors() carries input values (possible PHI); keep only location + type.
    return "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['type']}" for err in e.errors()[:5])


def _fail(state, kind: str, message: str, retryable: bool,
          reason: str | None = None, retry_after: int | None = None) -> dict:
    logger.error("intake_agent.fatal", kind=kind, message=message, retryable=retryable,
                 reason=reason, retry_after=retry_after)
    return {
        "patient_info": None,
        "current_agent": "intake",
        "errors": state.errors + [f"Intake {kind}: {message}"],
        "fatal_error": {
            "kind": kind, "message": message, "retryable": retryable,
            "reason": reason,            # e.g. quota_exhausted / rate_limited / auth_or_permission
            "retry_after": retry_after,  # seconds suggested by upstream, or None
        },
    }


def intake_agent(state) -> dict:
    """
    LangGraph node: Parse raw patient input into structured data.
    Reads: state.raw_input
    Writes: state.patient_info, state.current_agent, (on failure) state.fatal_error
    """
    logger.info("intake_agent.start", raw_input_len=len(state.raw_input or ""))

    raw = state.raw_input
    if not raw or not raw.strip():
        return _fail(state, "empty_input", "No raw input provided to Intake Agent", False)

    llm = get_chat_model(temperature=0.1)
    messages = [
        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
        HumanMessage(content=f"Patient narrative:\n\n{raw}"),
    ]

    last_problem = ""
    for attempt in range(MAX_PARSE_REPAIRS + 1):
        try:
            response = llm.invoke(messages)
        except Exception as e:  # network/auth/billing/rate-limit: classify, do not loop
            tier = classify_llm_error(e)
            kind = "llm_unavailable" if tier == "fatal" else "llm_transient"
            return _fail(
                state, kind, short_error(e), retryable=(tier != "fatal"),
                reason=failure_reason(e),
                retry_after=retry_after_seconds(e) if tier != "fatal" else None,
            )

        content = response.content if isinstance(response.content, str) else str(response.content)
        try:
            patient = parse_patient(content)
            break
        except json.JSONDecodeError as e:
            last_problem = f"invalid JSON ({e.msg})"
        except ValidationError as e:
            last_problem = f"schema error ({_summarize_validation_error(e)})"
        except (TypeError, ValueError) as e:
            last_problem = f"unexpected structure ({type(e).__name__})"

        logger.warning("intake_agent.parse_failed", attempt=attempt, problem=last_problem)
        # Repair round: show the model its own output plus the concrete problem.
        messages += [
            AIMessage(content=content),
            HumanMessage(content=f"Your previous reply was rejected: {last_problem}. Return ONLY the corrected JSON object."),
        ]
    else:
        return _fail(state, "llm_bad_output", last_problem, retryable=True)

    # Never log the patient's name (PHI); log shape only.
    logger.info(
        "intake_agent.success",
        symptoms=len(patient.symptoms),
        exam_findings=len(patient.exam_findings),
        missing_fields=patient.missing_fields,
        parse_attempts=attempt + 1,
    )
    return {"patient_info": patient.model_dump(mode="json"), "current_agent": "intake"}
