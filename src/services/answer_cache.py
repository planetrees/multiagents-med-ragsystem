"""Answer cache with single-flight, for direct RAG answers only.

The key contains every input that can change an answer: knowledge version,
retrieval and rerank configuration, prompt version and chat model. A rebuilt
index or a changed model therefore misses instead of serving a stale answer.
Only answers whose citations all validated are stored. Refusals and failures are
recomputed, so a transient outage is never cached.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from typing import Callable

from ..observability import metrics

metrics.describe("rag_cache_total", "Direct RAG answers by cache outcome")

_SPACE = re.compile(r"\s+")


def cache_key(prefix: str, *, index_version: str, retrieval: str, prompt_version: str, model: str,
              question: str) -> str:
    material = json.dumps(
        {"v": 1, "index": index_version, "retrieval": retrieval, "prompt": prompt_version, "model": model,
         "q": _SPACE.sub(" ", question.strip())},
        ensure_ascii=False, sort_keys=True,
    )
    return f"{prefix}:rag:{hashlib.sha256(material.encode()).hexdigest()[:32]}"


def retrieval_fingerprint(settings) -> str:
    """Models and switches that change which evidence reaches the prompt."""
    rerank = settings.rag_rerank_model if settings.rag_rerank_enabled else "off"
    return f"{settings.rag_backend}|{settings.rag_embedding_model}|{rerank}"


def get_or_compute(kv, key: str, compute: Callable[[], dict], *, ttl: float, wait: float,
                   cacheable: Callable[[dict], bool], poll: float = 0.05) -> tuple[dict, str]:
    """Return ``(value, status)``; status is hit, coalesced or miss.

    One caller per key computes. Concurrent callers wait for its result, so a hot
    question costs one model call instead of N. If the leader fails or is slow,
    followers compute on their own rather than wait forever.
    """
    raw = kv.get(key)
    if raw:
        metrics.inc("rag_cache_total", outcome="hit")
        return json.loads(raw), "hit"
    lock_key, token = key + ":lock", uuid.uuid4().hex
    # The lock outlives the follower wait but expires if the leader dies.
    leader = kv.acquire(lock_key, token, wait + 5)
    if not leader:
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            raw = kv.get(key)
            if raw:
                metrics.inc("rag_cache_total", outcome="coalesced")
                return json.loads(raw), "coalesced"
            if kv.get(lock_key) is None:  # leader finished without caching (refusal/error): stop waiting
                raw = kv.get(key)
                if raw:
                    metrics.inc("rag_cache_total", outcome="coalesced")
                    return json.loads(raw), "coalesced"
                break
            time.sleep(poll)
    try:
        value = compute()
        if cacheable(value):
            kv.setex(key, ttl, json.dumps(value, ensure_ascii=False))
        metrics.inc("rag_cache_total", outcome="miss")
        return value, "miss"
    finally:
        if leader:
            kv.release(lock_key, token)
