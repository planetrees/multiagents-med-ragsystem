"""Offline QA, vector retrieval and opt-in LLM generation with evidence."""

from __future__ import annotations

import base64
import hashlib
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import openai
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..agents.evidence_agent import answer_question
from ..config.llm import get_chat_model
from ..config.llm_errors import classify_llm_error, failure_reason, retry_after_seconds
from ..config.settings import get_settings
from ..observability import RequestTrace, current_trace, metrics
from ..security import SlidingWindowLimiter, auth_enabled, require_principal
from ..services.image_router import classify_png, ensure_samples, load_sample
from ..services.medical_kg import get_medical_kg, reload_medical_kg
from ..services.rag import IndexUnavailable, retrieve
from .limiter import Busy
from .routes import get_gate

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["Merged QA"])

MAX_IMAGE_BYTES = 4 * 1024 * 1024

_limiter: SlidingWindowLimiter | None = None


def _get_limiter() -> SlidingWindowLimiter:
    global _limiter
    if _limiter is None:
        _limiter = SlidingWindowLimiter(get_settings().qa_rate_limit_per_min, 60.0)
    return _limiter


def reset_limiter() -> None:
    global _limiter
    _limiter = None


def _admit(principal: str, route: str) -> None:
    allowed, retry = _get_limiter().allow(principal)
    if not allowed:
        metrics.inc("http_rejected_total", reason="qa_rate_limited")
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试",
                            headers={"Retry-After": str(retry)})


def _fingerprint(text: str) -> str:
    """Question text can be PHI-adjacent: logs and metrics only ever see a hash and a length."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _answer(question: str, route: str) -> dict:
    started = time.perf_counter()
    result = _kg_or_503().answer(question)
    elapsed = time.perf_counter() - started
    outcome = "answered" if result.get("answerable") else (result.get("refusal_reason") or "empty")
    metrics.inc("qa_requests_total", route=route, outcome=outcome)
    metrics.observe("qa_request_seconds", elapsed, route=route)
    logger.info("qa_answered", route=route, q_hash=_fingerprint(question), q_len=len(question),
                outcome=outcome, kg_route=result.get("trace", {}).get("route"),
                index_version=result.get("index_version"))
    return result


class KnowledgeRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)


class ImageSampleRequest(BaseModel):
    sample_id: str = Field(..., description="chest_xray | brain_mri | skin_lesion | ambiguous")
    question: str = Field(default="", max_length=500)


class ImageUploadRequest(BaseModel):
    image_base64: str = Field(..., min_length=16, description="PNG bytes, standard base64")
    question: str = Field(default="", max_length=500)
    filename: str = Field(default="")


def _kg_or_503():
    try:
        return get_medical_kg()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _with_knowledge(image: dict, question: str) -> dict:
    knowledge = None
    if question.strip():
        knowledge = _answer(question.strip(), "image_followup")
    elif image.get("handoff") == "knowledge_graph":
        knowledge = {
            "answer": "影像通道置信度不够，且没有附带文字问题。请补一句症状或病名，改走知识图谱。",
            "hits": [],
            "kg_mode": "offline_json",
            "neo4j_connected": False,
        }
    return {
        "channel": "image",
        "image": image,
        "knowledge": knowledge,
        "disclaimer": "影像结果只是模态分诊，不是诊断。知识图谱为离线 JSON，未连接 Neo4j。",
    }


@router.get("/qa/status")
def qa_status():
    samples = sorted(ensure_samples())
    try:
        kg = get_medical_kg()
    except FileNotFoundError as exc:
        return {
            "kg_ready": False,
            "detail": str(exc),
            "image_router": "pixel_heuristic",
            "vision_weights": "not_bundled",
            "samples": samples,
        }
    return {
        "kg_ready": True,
        "kg_mode": "offline_json",
        "neo4j_connected": False,
        "disease_count": kg.disease_count,
        "source": Path(kg.source).name,
        "index_version": kg.index_version,
        "image_router": "pixel_heuristic",
        "vision_weights": "not_bundled",
        "brain_tumor_model": "upstream_tbd",
        "samples": samples,
        "examples": [
            "肺炎有哪些症状",
            "糖尿病不能吃什么",
            "高血压看什么科",
        ],
    }


@router.post("/qa/knowledge")
def ask_knowledge(req: KnowledgeRequest, principal: str = Depends(require_principal)):
    _admit(principal, "knowledge")
    return _answer(req.question, "knowledge")


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="症状描述，口语可")
    mode: Literal["bm25", "overlap", "rrf", "hybrid"] = "rrf"
    top_k: int = Field(default=8, ge=1, le=20)


@contextmanager
def _rag_errors():
    try:
        yield
    except (IndexUnavailable, sqlite3.Error, ImportError, OSError) as exc:
        logger.warning("qa.index_unavailable", error_type=type(exc).__name__)
        raise HTTPException(503, "向量服务未就绪，请检查依赖并运行 python -m src.services.rag") from None
    except Busy:
        raise HTTPException(503, "请求繁忙", headers={"Retry-After": str(get_settings().retry_after_default)}) from None
    except openai.APIError as exc:
        retryable = classify_llm_error(exc) != "fatal"
        wait = retry_after_seconds(exc) or get_settings().retry_after_default
        raise HTTPException(503, {"reason": failure_reason(exc), "retryable": retryable},
                            headers={"Retry-After": str(wait)} if retryable else {}) from None
    except Exception as exc:
        logger.error("qa.rag_failed", error_type=type(exc).__name__)
        raise HTTPException(502, "检索或模型响应异常，未生成答案") from None


class RagRequest(KnowledgeRequest):
    mode: Literal["direct", "agent"] = "direct"


@router.post("/qa/rag")
def generate_answer(req: RagRequest, request: Request, principal: str = Depends(require_principal)):
    """Direct: retrieve then generate. Agent: model chooses read-only tools."""
    _admit(principal, "rag")
    if not get_settings().openai_api_key:
        raise HTTPException(503, "未配置支持生成的服务端模型")
    kg = _kg_or_503()
    trace = RequestTrace(request.state.request_id)
    token = current_trace.set(trace)
    try:
        gate = get_gate()
        with _rag_errors(), gate.slot():
            result = answer_question(kg, req.question, get_chat_model(temperature=0.0),
                                     agentic=req.mode == "agent")
            if trace.llm_totals()["calls"]:
                gate.on_success()
        metrics.inc("qa_requests_total", route="rag", outcome="answered" if result["answerable"] else "refused")
        return {**result, "mode": req.mode, "trace": trace.summary(),
                "disclaimer": "仅用于知识检索演示，引用编号校验不代表医学事实已核实。"}
    finally:
        current_trace.reset(token)


@router.post("/qa/retrieve")
def retrieve_candidates(req: RetrieveRequest, principal: str = Depends(require_principal)):
    """Expose the hybrid retriever directly: candidates with per-channel ranks and evidence lines."""
    _admit(principal, "retrieve")
    kg = _kg_or_503()
    if req.mode == "hybrid":
        with _rag_errors():
            return {**retrieve(kg, req.query, req.top_k), "mode": "hybrid",
                    "disclaimer": "候选仅代表资料相关性，并非诊断或患病概率。"}
    if kg.retriever is None:
        raise HTTPException(status_code=501, detail="混合检索未启用")
    from ..services.hybrid_retriever import SYMPTOM_SYNONYMS, normalise_query

    started = time.perf_counter()
    text = normalise_query(req.query, SYMPTOM_SYNONYMS)
    found = kg.retriever.search(text, kg.symptom_terms(text), top_k=req.top_k, mode=req.mode)
    metrics.inc("qa_requests_total", route="retrieve", outcome="answered" if found["candidates"] else "empty")
    metrics.observe("qa_request_seconds", time.perf_counter() - started, route="retrieve")
    return {
        "index_version": kg.index_version,
        "mode": req.mode,
        "candidates": [
            {"disease": c.disease, "score": round(c.score, 5), "bm25_rank": c.bm25_rank,
             "overlap_rank": c.overlap_rank, "matched_symptoms": c.matched_symptoms,
             "evidence": kg._cite(kg.diseases[c.disease], "疾病的症状")}
            for c in found["candidates"]
        ],
        "disclaimer": "候选只是知识库内词面匹配的排序，不是诊断。",
    }


@router.post("/qa/admin/reload")
def reload_index(principal: str = Depends(require_principal)):
    """Rebuild the index from disk and swap it in atomically. Refused when no API keys are configured."""
    if not auth_enabled():
        raise HTTPException(status_code=403, detail="未配置 API_KEYS，禁止管理接口")
    try:
        kg = reload_medical_kg()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metrics.inc("qa_requests_total", route="reload", outcome="answered")
    logger.info("qa_index_reloaded", index_version=kg.index_version, diseases=kg.disease_count)
    return {"reloaded": True, "index_version": kg.index_version, "diseases": kg.disease_count}


@router.post("/qa/image/sample")
def ask_image_sample(req: ImageSampleRequest, principal: str = Depends(require_principal)):
    _admit(principal, "image_sample")
    try:
        blob = load_sample(req.sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"未知样例 {req.sample_id}") from None
    try:
        image = classify_png(blob)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    image["sample_id"] = req.sample_id
    return _with_knowledge(image, req.question)


@router.post("/qa/image")
def ask_image_upload(req: ImageUploadRequest, principal: str = Depends(require_principal)):
    _admit(principal, "image_upload")
    try:
        blob = base64.b64decode(req.image_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="image_base64 不是合法的 base64") from exc
    if len(blob) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="图片超过 4MB")
    if not blob:
        raise HTTPException(status_code=422, detail="空文件")
    try:
        image = classify_png(blob)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"{exc}。请上传 8-bit 非隔行 PNG。页面上的样例就是这种格式。",
        ) from exc
    image["filename"] = req.filename
    return _with_knowledge(image, req.question)
