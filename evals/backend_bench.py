"""Local benchmark for the Redis limiter and the answer cache. No provider requests.

    $env:REDIS_URL = "redis://127.0.0.1:6390/0"; python -m evals.backend_bench

The model is a stub that sleeps ``MODEL_SECONDS``. Timings therefore show how much
work the cache removes from a slow upstream, not how fast any real model is. Without
REDIS_URL an in-process fakeredis server is used and Redis latency figures are omitted.
"""

import json
import os
import statistics
import tempfile
import threading
import time

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.api import qa_routes
from src.api import routes as api_routes
from src.api.limiter import ConcurrencyGate
from src.api.main import app
from src.config.settings import get_settings
from src.observability import TracedLLM
from src.security import RedisSlidingWindowLimiter, SlidingWindowLimiter
from src.services import answer_cache, rag
from src.services.kv import MemoryKV, RedisKV, ResilientKV, make_client, set_kv
from src.services.medical_kg import MedicalKG, bundled_demo_path

MODEL_SECONDS = 0.2
QUESTIONS = ["肺炎有哪些症状", "糖尿病有哪些症状", "高血压挂什么科", "偏头痛有哪些症状", "过敏性鼻炎有哪些症状"]


def make_kv(url):
    if url:
        return ResilientKV(RedisKV(make_client(url, 0.5)), MemoryKV()), url
    import fakeredis

    return ResilientKV(RedisKV(fakeredis.FakeRedis(decode_responses=True)), MemoryKV()), None


def limiter_scenario(kv, limit=100, per_replica=150):
    """Two replicas each receive 150 requests for one caller; the limit is 100 per minute."""
    prefix = f"bench-{int(time.time())}"
    local = [SlidingWindowLimiter(limit, 60) for _ in range(2)]
    shared = [RedisSlidingWindowLimiter(kv, limit, 60, prefix) for _ in range(2)]
    count = lambda ls: sum(l.allow("caller")[0] for l in ls for _ in range(per_replica))  # noqa: E731
    latencies = []
    for _ in range(300):
        started = time.perf_counter()
        shared[0].allow("latency-probe")
        latencies.append((time.perf_counter() - started) * 1000)
    latencies.sort()
    return {"limit_per_minute": limit, "requests_per_replica": per_replica,
            "admitted_local_limiters": count(local), "admitted_shared_limiter": count(shared),
            "limiter_call_ms_p50": round(statistics.median(latencies), 3),
            "limiter_call_ms_p95": round(latencies[int(len(latencies) * 0.95)], 3)}


class SlowModel:
    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def invoke(self, messages):
        with self._lock:
            self.calls += 1
        time.sleep(MODEL_SECONDS)
        return AIMessage(content=json.dumps({"answer": "资料列出相关信息[E1]。"}, ensure_ascii=False))


def cache_scenario(settings, kv, use_cache, requests=60, threads=12):
    set_kv(kv)
    model = SlowModel()
    qa_routes.get_chat_model = lambda **kw: TracedLLM(model)
    original = qa_routes.get_or_compute
    if not use_cache:
        qa_routes.get_or_compute = lambda kv, key, compute, **kw: (compute(), "miss")
    # The gate models limited upstream capacity: two concurrent generations.
    api_routes._gate = ConcurrencyGate(2, 30)
    latencies, outcomes, lock = [], [], threading.Lock()
    pending = list(range(requests))

    def worker():
        client = TestClient(app)
        while True:
            with lock:
                if not pending:
                    return
                i = pending.pop()
            started = time.perf_counter()
            body = client.post("/api/v1/qa/rag", json={"question": QUESTIONS[i % len(QUESTIONS)]})
            elapsed = time.perf_counter() - started
            with lock:
                latencies.append(elapsed)
                outcomes.append((body.status_code, body.json().get("cache")))

    wall = time.perf_counter()
    pool = [threading.Thread(target=worker) for _ in range(threads)]
    [t.start() for t in pool]
    [t.join() for t in pool]
    wall = time.perf_counter() - wall
    qa_routes.get_or_compute = original
    latencies.sort()
    return {"cache": use_cache, "requests": requests, "distinct_questions": len(QUESTIONS),
            "http_200": sum(s == 200 for s, _ in outcomes), "model_calls": model.calls,
            "outcomes": {k: sum(c == k for _, c in outcomes) for k in sorted({c for _, c in outcomes})},
            "wall_seconds": round(wall, 2), "latency_p50_s": round(statistics.median(latencies), 3),
            "latency_p95_s": round(latencies[int(len(latencies) * 0.95)], 3)}


def main():
    kv, url = make_kv(os.environ.get("REDIS_URL", ""))
    with tempfile.TemporaryDirectory() as tmp:
        settings = get_settings().model_copy(update={
            "rag_backend": "demo", "rag_index_dir": tmp, "openai_api_key": "offline-bench",
            "redis_url": url or "redis://fake", "redis_prefix": f"bench-{int(time.time())}",
            "qa_rate_limit_per_min": 100000})
        kg = MedicalKG.load(bundled_demo_path())
        rag.get_settings = lambda: settings
        qa_routes.get_settings = lambda: settings
        qa_routes.get_medical_kg = lambda: kg
        rag.build_index(kg, settings)
        qa_routes.reset_limiter()
        report = {"redis": "real server" if url else "fakeredis (in-process)", "model_stub_seconds": MODEL_SECONDS,
                  "limiter": limiter_scenario(kv)}
        report["without_cache"] = cache_scenario(settings, ResilientKV(None, MemoryKV()), use_cache=False)
        report["with_cache"] = cache_scenario(settings, kv, use_cache=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
