"""
FastAPI application entry point.

Provides the REST API for the clinical decision pipeline and the offline retrieval QA,
plus the operational surface: liveness/readiness probes, Prometheus metrics, request ids.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from ..config.settings import get_settings
from ..observability import metrics, new_request_id
from ..security import auth_enabled, require_principal
from ..services.image_router import ensure_samples
from .job_routes import router as job_router
from .qa_routes import router as qa_router
from .routes import router

logger = structlog.get_logger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not auth_enabled():
        logger.warning("security.auth_disabled", hint="set API_KEYS before exposing this service")
    try:  # build the graph (and open/purge the checkpoint DB) at boot so misconfiguration fails fast
        from ..graph.clinical_pipeline import get_pipeline
        get_pipeline()
    except Exception as exc:  # noqa: BLE001
        logger.error("startup.pipeline_failed", error_type=type(exc).__name__)
    yield


class RequestIdMiddleware:
    """Pure ASGI middleware: one request id per call, in logs (contextvars) and the response header."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        rid = new_request_id(incoming)
        scope.setdefault("state", {})["request_id"] = rid
        structlog.contextvars.bind_contextvars(request_id=rid)

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                if not any(k.lower() == b"x-request-id" for k, _ in headers):
                    headers.append((b"x-request-id", rid.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            structlog.contextvars.clear_contextvars()


app = FastAPI(
    title="MedWeave · 医衡",
    description=(
        "WeaveFlow · 病历分析、规则校验与人工复核。WeaveSearch · 检索、引用问答与只读工具。"
        "研究原型，仅限合成示例，不用于诊疗。"
    ),
    version="1.4.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

_origins = [o.strip() for o in get_settings().cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,  # auth is a header key, never a cookie -> no ambient credentials
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After"],
)
app.add_middleware(RequestIdMiddleware)

app.include_router(router, prefix="/api/v1")
app.include_router(qa_router, prefix="/api/v1")
app.include_router(job_router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
def index():
    """Lightweight single-page demo UI (static HTML, no build step)."""
    ensure_samples()
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/samples/{name}", include_in_schema=False)
def sample_image(name: str):
    """Built-in modality fixtures. Names are a fixed allow-list, not a path."""
    samples = ensure_samples()
    path = samples.get(name.removesuffix(".png"))
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="unknown sample")
    return FileResponse(path, media_type="image/png")


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "MedWeave", "version": app.version}


@app.get("/health/live")
def liveness():
    """Process is up. Never touches dependencies, so a slow DB cannot make an orchestrator restart us."""
    return {"status": "alive"}


@app.get("/health/ready")
def readiness():
    """Can we serve traffic? 503 only when the core clinical path is broken; optional parts mark 'degraded'."""
    settings = get_settings()
    components: dict[str, dict] = {}
    critical_ok = True

    try:
        from . import routes as routes_mod  # same accessor the request path uses

        pipeline = routes_mod.get_pipeline()
        saver = getattr(pipeline, "checkpointer", None)
        backend = type(saver).__name__ if saver is not None else "none"
        pending = len(saver.thread_ids()) if hasattr(saver, "thread_ids") else None
        components["pipeline"] = {"ok": True, "checkpointer": backend, "pending_reviews": pending,
                                  "hitl_enabled": settings.hitl_enabled}
    except Exception as exc:  # noqa: BLE001
        critical_ok = False
        components["pipeline"] = {"ok": False, "error_type": type(exc).__name__}

    components["llm"] = {"ok": bool(settings.openai_api_key), "configured": bool(settings.openai_api_key)}

    try:
        from ..services.medical_kg import get_medical_kg

        kg = get_medical_kg()
        components["knowledge_index"] = {"ok": True, "diseases": kg.disease_count,
                                         "index_version": getattr(kg, "index_version", None)}
    except FileNotFoundError:
        components["knowledge_index"] = {"ok": False, "error_type": "FileNotFoundError"}

    components["security"] = {"ok": auth_enabled(), "auth_enabled": auth_enabled()}

    from ..services.kv import get_kv

    kv = get_kv()
    # Unconfigured Redis is a valid single-replica setup. Configured but unreachable is degraded:
    # limits and cache still work per process, but replicas no longer share them.
    components["redis"] = {"ok": kv.ping(), "configured": bool(settings.redis_url), "backend": kv.backend}

    optional_ok = all(c["ok"] for name, c in components.items() if name != "pipeline")
    status = "ready" if critical_ok and optional_ok else ("degraded" if critical_ok else "not_ready")
    return JSONResponse(status_code=200 if critical_ok else 503, content={"status": status, "components": components})


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(_: str = Depends(require_principal)):
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")
