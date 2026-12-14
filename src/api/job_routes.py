"""Async RAG jobs: submit now, poll later. Needs Redis (REDIS_URL) and a running `python -m src.worker`."""

from __future__ import annotations

import re

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Path
from fastapi.responses import JSONResponse

from ..config.settings import get_settings
from ..security import require_principal
from ..services.jobs import IdempotencyConflict, JobQueue, QueueFull
from ..services.kv import get_kv
from .qa_routes import KnowledgeRequest, _admit

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["Async jobs"])

IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9_\-]{8,64}$")
_cache: tuple[object, JobQueue] | None = None


def make_queue(client, settings) -> JobQueue:
    return JobQueue(client, settings.redis_prefix, max_attempts=settings.jobs_max_attempts,
                    backoff=settings.jobs_backoff_seconds, visibility=settings.jobs_visibility_seconds,
                    ttl=settings.jobs_result_ttl_seconds, max_backlog=settings.jobs_max_queue)


def get_queue() -> JobQueue:
    """The queue is Redis-only: an in-process fallback would silently lose jobs on restart, so refuse instead."""
    global _cache
    settings = get_settings()
    kv = get_kv()
    if not settings.redis_url or kv.primary is None or kv.backend != "redis":
        raise HTTPException(503, "异步任务需要可用的 Redis（REDIS_URL）", headers={"Retry-After": "15"})
    if _cache is None or _cache[0] is not kv.primary.client:
        _cache = (kv.primary.client, make_queue(kv.primary.client, settings))
    return _cache[1]


def reset_queue() -> None:
    global _cache
    _cache = None


def _redis_down(exc: Exception):
    logger.warning("jobs.redis_error", error_type=type(exc).__name__)
    return HTTPException(503, "任务队列暂不可用", headers={"Retry-After": "15"})


@router.post("/qa/rag/jobs")
def submit_job(req: KnowledgeRequest, principal: str = Depends(require_principal),
               idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    """Same principal + same Idempotency-Key + same body → the same job (200); a different body → 409."""
    _admit(principal, "rag_job")
    if idempotency_key is not None and not IDEMPOTENCY_KEY.match(idempotency_key):
        raise HTTPException(422, "Idempotency-Key 需为 8-64 位字母、数字、下划线或连字符")
    queue = get_queue()
    try:
        submitted = queue.submit(principal, {"question": req.question}, idempotency_key)
    except QueueFull:
        raise HTTPException(503, "任务队列已满", headers={"Retry-After": "30"}) from None
    except IdempotencyConflict:
        raise HTTPException(409, "同一个 Idempotency-Key 不能对应不同请求内容") from None
    except Exception as exc:  # noqa: BLE001 - redis connection/timeouts
        raise _redis_down(exc) from None
    url = f"/api/v1/qa/rag/jobs/{submitted.job_id}"
    body = {"job_id": submitted.job_id, "created": submitted.created, "status_url": url}
    if submitted.created:
        return JSONResponse({**body, "status": "queued"}, status_code=202, headers={"Location": url})
    try:
        current = queue.get(submitted.job_id, principal)
    except Exception as exc:  # noqa: BLE001
        raise _redis_down(exc) from None
    return JSONResponse({**body, "status": current["status"] if current else "unknown"}, headers={"Location": url})


@router.get("/qa/rag/jobs/{job_id}")
def job_status(job_id: str = Path(..., pattern=r"^[0-9a-f]{32}$"), principal: str = Depends(require_principal)):
    queue = get_queue()
    try:
        view = queue.get(job_id, principal)
    except Exception as exc:  # noqa: BLE001
        raise _redis_down(exc) from None
    if view is None:
        raise HTTPException(404, "任务不存在或已过期")
    return view
