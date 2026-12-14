"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM (supports OpenAI and OpenAI-compatible providers such as DeepSeek / DashScope)
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_timeout: float = 60.0
    llm_max_retries: int = 2

    # Request admission control for POST /clinical/analyze
    max_concurrent_analyses: int = 2      # permits; used when upstream_rpm_limit is 0 (unknown)
    analyze_queue_timeout: float = 10.0   # seconds a request may wait for a permit
    retry_after_default: int = 5          # Retry-After (s) when upstream gave no hint
    # If upstream_rpm_limit > 0, permits are COMPUTED (limiter.suggest_permits) and
    # max_concurrent_analyses is ignored. Measure calls/seconds from your own logs.
    upstream_rpm_limit: int = 0           # vendor requests-per-minute for this key (0 = unknown)
    calls_per_pipeline: float = 5.5       # avg LLM calls per run incl. repair/replan rounds
    pipeline_seconds: float = 15.0        # avg end-to-end seconds per run (look at P95 too)
    rpm_safety: float = 0.8               # keep 20% headroom for SDK retries / bursts
    service_instances: int = 1            # replicas sharing the same upstream key
    # Adaptive concurrency (AIMD): permits above become the CEILING; the live limit
    # drops on real 429s and creeps back up after clean runs.
    adaptive_concurrency: bool = True
    aimd_decrease_factor: float = 0.5
    aimd_increase_after: int = 20         # clean pipelines before +1 permit
    aimd_cooldown: float = 10.0           # seconds; a burst of 429s counts once
    aimd_jitter: float = 0.2              # +0..20% random cooldown, de-syncs replicas

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "clinical_decision"
    postgres_user: str = "postgres"
    postgres_password: str = ""

    # Neo4j (not used by the offline Q&A graph; kept so old env files still parse)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    # Empty → sibling RAGQnASystem data/medical.json, else python/data/kg_demo.jsonl
    medical_kg_json: str = ""
    # No model downloads in the default offline demo. Build the index explicitly.
    rag_backend: Literal["demo", "fastembed"] = "demo"
    rag_index_dir: str = ".medweave"
    rag_embedding_model: str = "BAAI/bge-small-zh-v1.5"
    rag_rerank_model: str = "BAAI/bge-reranker-base"
    rag_rerank_enabled: bool = True

    # Optional Redis for multi-replica rate limiting, answer cache and chat sessions.
    # Empty = in-process equivalents (single replica, lost on restart).
    redis_url: str = ""
    redis_prefix: str = "medweave"
    redis_timeout: float = 0.25            # connect/read timeout; a slow Redis must not stall requests
    redis_retry_after: float = 15.0        # seconds to skip Redis after a failure before probing again
    # Direct RAG answers are cached only when every citation validated.
    rag_cache_ttl_seconds: int = 3600
    rag_flight_wait_seconds: float = 8.0   # followers wait this long for the leader before computing
    # Chat sessions keep question/answer text for context, so retention is short and bounded.
    session_ttl_seconds: int = 1800
    session_max_turns: int = 4
    # Estimated prompt tokens (see agents/context.py) available for history + evidence.
    context_token_budget: int = 1800
    context_item_tokens: int = 420

    # SSE streaming (/qa/rag/stream). A stream holds one concurrency permit for its whole life.
    stream_max_seconds: float = 60.0        # hard ceiling per stream; protects permits from a stalled upstream
    stream_heartbeat_seconds: float = 10.0  # SSE comment sent when no token arrived (keeps proxies from closing)
    stream_queue_chunks: int = 64           # bounded hand-off between the model thread and the socket
    llm_stream_usage: bool = False          # ask the upstream for token usage in streams (provider dependent)

    # Redis Streams job queue (/qa/rag/jobs + `python -m src.worker`). Needs REDIS_URL.
    jobs_max_attempts: int = 3
    jobs_backoff_seconds: float = 2.0       # delay before retry n = base * 2^(n-1), plus jitter
    jobs_visibility_seconds: float = 60.0   # a delivered-but-unacked job older than this is reclaimed
    jobs_result_ttl_seconds: int = 3600
    jobs_max_queue: int = 200               # submit is refused (503) beyond this backlog

    # FHIR
    fhir_server_url: str = "http://localhost:8080/fhir"

    # --- Security ---
    # Comma-separated API keys. Empty = auth disabled (local dev only; /health/ready reports it).
    api_keys: str = ""
    # Browser origins allowed by CORS. Credentials are never allowed (we use header keys, not cookies).
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"
    # Per-principal ceiling for the retrieval endpoints (requests per 60 s window).
    qa_rate_limit_per_min: int = 600

    # --- Harness: human-in-the-loop + durable checkpoints ---
    # Pause before coding/audit when the rule engine still sees a blocking drug conflict.
    hitl_enabled: bool = True
    # "" = in-process MemorySaver (lost on restart). A file path = SQLite write-through saver.
    checkpoint_db: str = ""
    # Pending (awaiting-review) threads older than this are purged at startup, bounding PHI retention.
    checkpoint_ttl_seconds: int = 24 * 3600

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
