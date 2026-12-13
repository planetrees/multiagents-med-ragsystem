"""
Diagnosis Agent — Differential diagnosis based on structured patient data.

Responsibilities:
  - Retrieve candidate diseases from the deterministic GraphRAG map (offline)
  - Ask the LLM to produce a ranked differential diagnosis grounded in that context
  - Validate output shape; classify LLM failures the same way Intake does
  - Annotate missing-info gaps instead of empty-looping back to Intake

【中文说明】诊断节点 = 流水线第 2 步，负责"鉴别诊断"：
  给定 Intake 结构化好的患者信息，列出"最可能的病 + 其他需要排除的病"，
  每个都带置信度、支持证据和推理；并告诉下游还缺哪些关键信息。
  它不开药（Treatment 做）、不出正式编码（Coding 做），只给 icd10_hint 供 Coding 对照。

处理流程（Retrieve -> Generate -> Validate -> Annotate）：
  1. 检索：用症状/主诉/检查发现去查离线知识字典，拿到候选疾病（确定性、无 LLM）
  2. 生成：把患者信息 + 候选列表交给 LLM，产出鉴别诊断 JSON
  3. 校验：Pydantic 校验结构与置信度范围，格式错误最多修复 1 次
  4. 标注：附上检索来源、合并 Intake 的缺失字段为 info_gaps

输入（读 state.patient_info，即 Intake 的输出）示例：
  {
    "age": 45, "gender": "male",
    "chief_complaint": "fever and cough",
    "symptoms": [{"name": "fever"}, {"name": "productive cough"}],
    "exam_findings": ["Chest X-ray: right lower lobe infiltrate"],
    "allergies": [{"substance": "penicillin"}],
    "missing_fields": []
  }

输出（写回 state 的增量）示例：
  {
    "diagnosis": {
      "primary_diagnosis": {
        "disease_name": "Community-acquired pneumonia",
        "icd10_hint": "J18.1", "confidence": 0.85,
        "evidence": ["fever 39.2C", "productive cough", "RLL infiltrate on X-ray"],
        "reasoning": "..."
      },
      "differential_list": [
        {"disease_name": "Influenza", "icd10_hint": "J11.1", "confidence": 0.3, ...}
      ],
      "recommended_tests": ["sputum culture", "blood culture"],
      "info_gaps": [],
      "knowledge_graph_hits": [
        {"disease": "Pneumonia", "symptom_match_count": 4,
         "matched_symptom_keys": ["cough", "fever"], "icd10_code": "J18.9"}, ...
      ],
      "knowledge_graph_mode": "offline_map"
    },
    "needs_more_info": false,
    "current_agent": "diagnosis",
    "diagnosis_rounds": 1
  }

失败时（如上游 402 欠费）输出：
  {"diagnosis": None,
   "fatal_error": {"kind": "llm_unavailable", "reason": "quota_exhausted", "retryable": False, ...}}
  -> 图在 _route_after_diagnosis 直接结束，不再调用 Treatment。
"""

from __future__ import annotations
import json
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
from ..models.diagnosis import DifferentialDiagnosis
from ..services.graphrag_service import get_graphrag_service
from .common import JsonParseError, call_json

logger = structlog.get_logger(__name__)

# JSON/结构不合格时，最多再让模型改 1 次（总共最多 2 次 LLM 调用）
MAX_PARSE_REPAIRS = 1

# 系统提示词：规定角色、输出 JSON 结构，以及"不准编造检查结果"等规则
DIAGNOSIS_SYSTEM_PROMPT = """You are an expert diagnostician performing differential diagnosis. Given structured patient information and (when provided) a knowledge-graph candidate list, produce a comprehensive differential diagnosis.

Return a JSON object with this structure:
{
  "primary_diagnosis": {
    "disease_name": "most likely diagnosis",
    "icd10_hint": "approximate ICD-10 code (e.g., J18.9)",
    "confidence": 0.85,
    "evidence": ["supporting finding 1", "supporting finding 2"],
    "reasoning": "clinical reasoning explanation"
  },
  "differential_list": [
    {
      "disease_name": "alternative diagnosis",
      "icd10_hint": "ICD-10 code",
      "confidence": 0.6,
      "evidence": ["evidence 1"],
      "reasoning": "why this is considered"
    }
  ],
  "recommended_tests": ["test 1 to confirm/rule out", "test 2"],
  "clinical_notes": "overall clinical impression",
  "knowledge_sources": ["source 1", "source 2"],
  "needs_more_info": false,
  "info_gaps": ["what critical info is missing, if any"]
}

Rules:
- Confidence scores must be between 0 and 1.
- Provide at least 2-3 differential diagnoses when possible.
- Prefer grounding primary/differential names in the knowledge-graph candidates when they fit the evidence; you MAY propose diseases outside the list if the evidence clearly supports them, and must say so in reasoning.
- List evidence from the patient data that supports each diagnosis.
- If critical information is missing, set needs_more_info to true AND list concrete gaps in info_gaps. Do NOT invent labs/imaging that are not in the input.
- Use standard medical terminology and ICD-10 code hints.
- Return ONLY valid JSON, no markdown fences."""


def _symptom_names(patient_info: dict) -> list[str]:
    """收集用于检索的关键词：症状名 + 主诉 + 检查发现。
    例：["fever", "productive cough", "fever and cough", "Chest X-ray: ... infiltrate"]
    """
    names = []
    for s in patient_info.get("symptoms") or []:
        if isinstance(s, dict) and s.get("name"):
            names.append(str(s["name"]))
        elif isinstance(s, str) and s.strip():
            names.append(s)
    complaint = patient_info.get("chief_complaint")
    if complaint:
        names.append(str(complaint))
    for finding in patient_info.get("exam_findings") or []:
        if finding:
            names.append(str(finding))
    return names


def retrieve_kg_candidates(patient_info: dict, top_k: int = 8) -> list[dict]:
    """Deterministic GraphRAG retrieval (offline map; Neo4j is unused).

    返回按命中次数排序的候选疾病，例：
      [{"disease": "Pneumonia", "symptom_match_count": 4,
        "matched_symptom_keys": ["cough", "fever"], "icd10_code": "J18.9", ...}, ...]
    注意：symptom_match_count 是命中次数，主诉和症状里重复出现的词会叠加计数，
    只用于排序参考，不是概率。
    """
    service = get_graphrag_service()
    hits = service.find_diseases_by_symptoms(_symptom_names(patient_info))
    return hits[:top_k]


def parse_diagnosis(data: dict) -> tuple[dict, bool, list[str]]:
    """Validate with Pydantic; return (diagnosis_dict, needs_more_info, info_gaps).

    needs_more_info / info_gaps 先从字典里取出来单独返回，其余字段交给
    DifferentialDiagnosis 校验（如 confidence 必须在 0~1，不合格抛 ValidationError）。
    """
    needs_more = bool(data.pop("needs_more_info", False))
    info_gaps = data.pop("info_gaps", []) or []
    if not isinstance(info_gaps, list):
        info_gaps = [str(info_gaps)]
    model = DifferentialDiagnosis(**data)
    out = model.model_dump(mode="json")
    out["info_gaps"] = [str(g) for g in info_gaps]
    return out, needs_more, out["info_gaps"]


def _fail(state, kind: str, message: str, retryable: bool,
          reason: str | None = None, retry_after: int | None = None) -> dict:
    """统一的失败返回：写 fatal_error，路由据此结束整张图，API 据此返回非 200。"""
    logger.error("diagnosis_agent.fatal", kind=kind, message=message, retryable=retryable,
                 reason=reason, retry_after=retry_after)
    return {
        "diagnosis": None,
        "needs_more_info": False,
        "current_agent": "diagnosis",
        "diagnosis_rounds": state.diagnosis_rounds + 1,
        "errors": state.errors + [f"Diagnosis {kind}: {message}"],
        "fatal_error": {
            "kind": kind, "message": message, "retryable": retryable,
            "reason": reason, "retry_after": retry_after,
        },
    }


def _summarize_validation_error(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['type']}" for err in e.errors()[:5])


def diagnosis_agent(state) -> dict:
    """
    LangGraph node: Generate differential diagnosis from patient info.
    Reads: state.patient_info
    Writes: state.diagnosis, state.needs_more_info, state.current_agent,
            (on failure) state.fatal_error
    """
    logger.info("diagnosis_agent.start")

    patient_info = state.patient_info
    if not patient_info:
        # Intake should have ended the graph already; if we still get here, fail fast
        # instead of setting needs_more_info (which used to empty-loop back to Intake).
        return _fail(state, "empty_input", "No patient info available for diagnosis", False)

    # --- 1. 检索 Retrieve (deterministic) ---
    kg_hits = retrieve_kg_candidates(patient_info)
    kg_block = (
        "Knowledge-graph candidates (symptom match counts; demo offline map, not Neo4j):\n"
        + json.dumps(kg_hits, indent=2, ensure_ascii=False)
        if kg_hits else
        "Knowledge-graph candidates: none matched the offline demo map "
        "(symptoms may be non-English or outside the subset)."
    )

    # --- 2. 生成 Generate：患者信息 + 候选列表 + Intake 标出的缺失字段 一起交给 LLM ---
    # temperature=0.2：比抽取(0.1)稍高，给鉴别诊断留一点发散空间
    llm = get_chat_model(temperature=0.2)
    patient_summary = json.dumps(patient_info, indent=2, ensure_ascii=False)
    missing = patient_info.get("missing_fields") or []
    missing_note = (
        f"\nIntake already marked these fields as missing: {missing}. "
        "Reflect them in info_gaps if they matter clinically; do not invent values."
        if missing else ""
    )

    messages = [
        SystemMessage(content=DIAGNOSIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Patient information:\n\n{patient_summary}\n\n"
                f"{kg_block}\n{missing_note}\n\n"
                "Provide your differential diagnosis."
            )
        ),
    ]

    last_problem = ""
    diagnosis_data = None
    needs_more = False
    info_gaps: list[str] = []
    raw = ""

    # --- 3. 校验 Validate：三类失败分开处理 ---
    #   JSON 坏了        -> 把错误回喂给模型修 1 次
    #   结构/范围不合格   -> 同上
    #   网络/鉴权/欠费    -> 不重试，直接 fatal_error（SDK 已经自带重试）
    for attempt in range(MAX_PARSE_REPAIRS + 1):
        try:
            data, raw = call_json(llm, messages)
        except JsonParseError as e:
            last_problem = str(e)
            raw = e.raw
            logger.warning("diagnosis_agent.parse_failed", attempt=attempt, problem=last_problem)
            if attempt >= MAX_PARSE_REPAIRS:
                return _fail(state, "llm_bad_output", last_problem, True)
            messages = messages + [
                AIMessage(content=raw or ""),
                HumanMessage(content=f"Your previous reply was rejected: {last_problem}. Return ONLY the corrected JSON object."),
            ]
            continue
        except Exception as e:
            tier = classify_llm_error(e)
            kind = "llm_unavailable" if tier == "fatal" else "llm_transient"
            return _fail(
                state, kind, short_error(e), retryable=(tier != "fatal"),
                reason=failure_reason(e),
                retry_after=retry_after_seconds(e) if tier != "fatal" else None,
            )

        try:
            diagnosis_data, needs_more, info_gaps = parse_diagnosis(data)
            break
        except ValidationError as e:
            last_problem = f"schema error ({_summarize_validation_error(e)})"
            logger.warning("diagnosis_agent.schema_failed", attempt=attempt, problem=last_problem)
            if attempt >= MAX_PARSE_REPAIRS:
                return _fail(state, "llm_bad_output", last_problem, True)
            messages = messages + [
                AIMessage(content=raw),
                HumanMessage(content=f"Your previous reply was rejected: {last_problem}. Return ONLY the corrected JSON object."),
            ]
    else:
        return _fail(state, "llm_bad_output", last_problem or "unparseable diagnosis", True)

    # --- 4. 标注 Annotate ---
    # Annotate retrieval provenance (never claimed as Neo4j).
    diagnosis_data["knowledge_graph_hits"] = kg_hits
    diagnosis_data["knowledge_graph_mode"] = "offline_map"
    if needs_more and not info_gaps:
        info_gaps = ["model set needs_more_info=true without listing gaps"]
        diagnosis_data["info_gaps"] = info_gaps

    # Intake missing_fields that the model ignored still count as gaps for routing/UI.
    for field in missing:
        tag = f"intake_missing:{field}"
        if tag not in info_gaps:
            info_gaps.append(tag)
    diagnosis_data["info_gaps"] = info_gaps
    if info_gaps:
        needs_more = True

    primary = (diagnosis_data.get("primary_diagnosis") or {}).get("disease_name")
    logger.info(
        "diagnosis_agent.success",
        primary=primary,
        kg_hits=len(kg_hits),
        needs_more_info=needs_more,
        info_gaps=len(info_gaps),
    )
    return {
        "diagnosis": diagnosis_data,
        # Flag is kept for the API/UI, but the graph no longer empty-loops to Intake
        # (same raw_input cannot converge). See _route_after_diagnosis.
        "needs_more_info": needs_more,
        "current_agent": "diagnosis",
        "diagnosis_rounds": state.diagnosis_rounds + 1,
    }
