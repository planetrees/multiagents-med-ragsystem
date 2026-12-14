"""Job worker: ``python -m src.worker [--concurrency N]``.

Runs the same direct-RAG path as ``POST /qa/rag`` (answer cache, concurrency gate, context budget),
so an async job and a synchronous call give the same answer for the same question.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sqlite3
import threading
import time

import openai
import structlog

from .agents.context import ContextBudget
from .agents.evidence_agent import PROMPT_VERSION, answer_question
from .api.job_routes import make_queue
from .api.limiter import Busy
from .api.routes import get_gate
from .config.llm import get_chat_model
from .config.llm_errors import classify_llm_error, retry_after_seconds
from .config.settings import get_settings
from .observability import RequestTrace, current_trace
from .services.answer_cache import cache_key, get_or_compute, retrieval_fingerprint
from .services.jobs import JobQueue, RetryableJobError
from .services.kv import get_kv, make_client
from .services.medical_kg import get_medical_kg
from .services.rag import IndexUnavailable

logger = structlog.get_logger(__name__)


def rag_handler(payload: dict) -> dict:
    """Answer one queued question. Transient failures become RetryableJobError; anything else is final."""
    settings = get_settings()
    question = payload["question"]
    trace = RequestTrace(f"job-{int(time.time() * 1000)}")
    token = current_trace.set(trace)
    try:
        kg = get_medical_kg()
        gate = get_gate()

        def compute() -> dict:
            budget = ContextBudget(settings.context_token_budget, settings.context_item_tokens)
            with gate.slot():
                result = answer_question(kg, question, get_chat_model(temperature=0.0), budget=budget)
                if trace.llm_totals()["calls"]:
                    gate.on_success()
            return result

        key = cache_key(settings.redis_prefix, index_version=kg.index_version,
                        retrieval=retrieval_fingerprint(settings), prompt_version=PROMPT_VERSION,
                        model=settings.openai_model, question=question)
        result, cache = get_or_compute(get_kv(), key, compute, ttl=settings.rag_cache_ttl_seconds,
                                       wait=settings.rag_flight_wait_seconds,
                                       cacheable=lambda r: bool(r["answerable"] and r["citations"]))
        return {**result, "cache": cache, "trace": trace.summary()}
    except Busy:
        raise RetryableJobError("busy") from None
    except (IndexUnavailable, sqlite3.Error, OSError) as exc:
        raise RetryableJobError(f"index_unavailable:{type(exc).__name__}") from None
    except openai.APIError as exc:
        if classify_llm_error(exc) == "fatal":
            raise
        raise RetryableJobError(f"llm:{type(exc).__name__}", retry_after_seconds(exc)) from None
    finally:
        current_trace.reset(token)


def worker_loop(queue: JobQueue, consumer: str, stop: threading.Event, handler=rag_handler) -> None:
    while not stop.is_set():
        try:
            queue.run_once(consumer, handler, block_ms=1000)
        except Exception as exc:  # noqa: BLE001 - Redis hiccup: back off, never spin or die
            logger.warning("worker.loop_error", error_type=type(exc).__name__)
            stop.wait(2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="MedWeave async job worker")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    settings = get_settings()
    if not settings.redis_url:
        raise SystemExit("REDIS_URL is required: the job queue lives in Redis")
    # XREADGROUP blocks for up to 1 s, so this client's socket timeout must exceed it (the API client's must not).
    client = make_client(settings.redis_url, timeout=10.0)
    queue = make_queue(client, settings)
    queue.ensure_group()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    base = f"{socket.gethostname()}-{os.getpid()}"
    threads = [threading.Thread(target=worker_loop, args=(queue, f"{base}-{i}", stop), name=f"worker-{i}")
               for i in range(args.concurrency)]
    logger.info("worker.started", consumers=args.concurrency, stream=queue.stream)
    for t in threads:
        t.start()
    while not stop.is_set():
        stop.wait(0.5)
    for t in threads:  # finish the job in hand; an unacked one is reclaimed by another worker after `visibility`
        t.join(timeout=30)


if __name__ == "__main__":
    main()
