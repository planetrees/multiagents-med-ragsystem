"""Redis Streams job queue: idempotent submit, retry/backoff, DLQ, crash redelivery, HTTP surface.

fakeredis runs the real Lua scripts and implements consumer groups / XAUTOCLAIM. Time is injected for
backoff; the visibility timeout uses real (tiny) sleeps because Redis measures idle time itself.
"""

import time
from types import SimpleNamespace

import fakeredis
import pytest
from fastapi.testclient import TestClient

from src.api import job_routes, qa_routes
from src.api.main import app
from src.config.settings import get_settings
from src.security import auth
from src.services.jobs import GROUP, IdempotencyConflict, JobQueue, QueueFull, RetryableJobError
from src.services.kv import MemoryKV, RedisKV, ResilientKV, set_kv


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def env():
    client = fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)
    clock = Clock()
    queue = JobQueue(client, "t", max_attempts=3, backoff=2.0, visibility=0.05, ttl=60, max_backlog=5,
                     clock=clock, jitter=lambda: 0.0)
    return SimpleNamespace(client=client, queue=queue, clock=clock)


def ok(payload):
    return {"echo": payload["question"]}


def test_same_key_same_body_is_one_job_and_different_body_conflicts(env):
    q = env.queue
    first = q.submit("alice", {"question": "肺炎有哪些症状"}, "key-0000001")
    again = q.submit("alice", {"question": "肺炎有哪些症状"}, "key-0000001")
    assert first.created and not again.created and first.job_id == again.job_id
    assert q.backlog() == 1                                          # the replay did not enqueue a second message
    with pytest.raises(IdempotencyConflict):
        q.submit("alice", {"question": "高血压怎么办"}, "key-0000001")
    assert q.submit("bob", {"question": "肺炎有哪些症状"}, "key-0000001").job_id != first.job_id   # keys are per principal
    assert q.submit("alice", {"question": "肺炎有哪些症状"}).job_id != first.job_id               # no key: always new


def test_success_stores_result_acks_and_hides_it_from_other_principals(env):
    q = env.queue
    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    assert q.run_once("w1", ok, block_ms=0) == "done"
    assert q.get(job.job_id, "alice") == {"job_id": job.job_id, "status": "done", "attempts": 1,
                                          "result": {"echo": "肺炎有哪些症状"}}
    assert q.get(job.job_id, "bob") is None and q.backlog() == 0
    assert env.client.xpending(q.stream, GROUP)["pending"] == 0
    assert q.run_once("w1", ok, block_ms=0) is None                  # idle


def test_transient_failure_backs_off_exponentially_then_goes_to_dlq(env):
    q, calls = env.queue, []

    def flaky(payload):
        calls.append(env.clock.now)
        raise RetryableJobError("llm:RateLimitError")

    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    assert q.run_once("w1", flaky, block_ms=0) == "retry"
    assert q.get(job.job_id, "alice")["status"] == "retrying" and q.backlog() == 1   # parked in the delayed set
    assert q.run_once("w1", flaky, block_ms=0) is None                                # not due yet
    env.clock.now += 1.9
    assert q.run_once("w1", flaky, block_ms=0) is None
    env.clock.now += 0.2                                                              # 2 s after the first failure
    assert q.run_once("w1", flaky, block_ms=0) == "retry"
    env.clock.now += 3.9
    assert q.run_once("w1", flaky, block_ms=0) is None                                # second delay is 4 s
    env.clock.now += 0.2
    assert q.run_once("w1", flaky, block_ms=0) == "dead"
    view = q.get(job.job_id, "alice")
    assert view["status"] == "dead" and view["attempts"] == 3 and view["error"].startswith("retries_exhausted")
    assert env.client.xlen(q.dlq) == 1 and q.backlog() == 0 and len(calls) == 3


def test_retry_then_success_counts_attempts(env):
    q, state = env.queue, {"n": 0}

    def once_flaky(payload):
        state["n"] += 1
        if state["n"] == 1:
            raise RetryableJobError("busy", delay=0.5)           # upstream Retry-After style override
        return ok(payload)

    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    assert q.run_once("w1", once_flaky, block_ms=0) == "retry"
    env.clock.now += 0.6
    assert q.run_once("w1", once_flaky, block_ms=0) == "done"
    assert q.get(job.job_id, "alice")["attempts"] == 2


def test_non_retryable_failure_is_dead_immediately_and_stores_only_the_error_type(env):
    q = env.queue

    def bad(payload):
        raise ValueError("patient 张三 secret")

    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    assert q.run_once("w1", bad, block_ms=0) == "dead"
    view = q.get(job.job_id, "alice")
    assert view["error"] == "failed:ValueError" and "张三" not in str(view)
    assert "张三" not in str(env.client.xrange(q.dlq))


def test_crashed_worker_job_is_reclaimed_and_a_poison_job_stops_after_max_attempts(env):
    q, runs = env.queue, []

    def dies(payload):
        runs.append(1)
        raise SystemExit("killed")                                # BaseException: leaves the message un-acked

    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    for expected_runs in (1, 2, 3):
        with pytest.raises(SystemExit):
            q.run_once("w-crash", dies, block_ms=0)
        assert len(runs) == expected_runs
        assert q.run_once("w-other", dies, block_ms=0) is None           # still inside the visibility window
        time.sleep(0.08)
    assert q.run_once("w-other", dies, block_ms=0) == "dead"             # 4th delivery: refused without running
    assert len(runs) == 3 and q.get(job.job_id, "alice")["error"] == "max_attempts_exceeded"
    assert env.client.xlen(q.dlq) == 1


def test_reclaimed_job_succeeds_on_another_worker(env):
    q = env.queue
    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    with pytest.raises(SystemExit):
        q.run_once("w-crash", lambda p: (_ for _ in ()).throw(SystemExit()), block_ms=0)
    time.sleep(0.08)
    assert q.run_once("w-other", ok, block_ms=0) == "done"
    assert q.get(job.job_id, "alice")["attempts"] == 2 and q.backlog() == 0


def test_duplicate_delivery_of_a_finished_job_is_skipped_not_rerun(env):
    q = env.queue
    job = q.submit("alice", {"question": "肺炎有哪些症状"})
    q.run_once("w1", ok, block_ms=0)
    env.client.xadd(q.stream, {"job_id": job.job_id})                    # e.g. a promoted retry that raced a success
    ran = []
    assert q.run_once("w1", lambda p: ran.append(1), block_ms=0) == "skipped" and not ran
    assert q.get(job.job_id, "alice")["status"] == "done" and q.backlog() == 0


def test_backlog_limit_rejects_new_jobs_but_not_replays(env):
    q = env.queue
    first = q.submit("alice", {"question": "问题一二"}, "key-0000001")
    for i in range(4):
        q.submit("alice", {"question": f"问题{i}三"})
    with pytest.raises(QueueFull):
        q.submit("alice", {"question": "再来一个"})
    assert q.submit("alice", {"question": "问题一二"}, "key-0000001").job_id == first.job_id


# ------------------------------------ HTTP surface ------------------------------------ #

@pytest.fixture
def api(monkeypatch):
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    set_kv(ResilientKV(RedisKV(client), MemoryKV()))
    settings = get_settings().model_copy(update={"redis_url": "redis://fake", "qa_rate_limit_per_min": 600,
                                                 "jobs_max_queue": 3})
    monkeypatch.setattr(job_routes, "get_settings", lambda: settings)
    monkeypatch.setattr(qa_routes, "get_settings", lambda: settings)
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(api_keys="key-alice,key-bob"))
    qa_routes.reset_limiter()
    job_routes.reset_queue()
    yield SimpleNamespace(http=TestClient(app), queue=job_routes.get_queue(), settings=settings)
    job_routes.reset_queue()
    qa_routes.reset_limiter()


def H(who="alice", **extra):
    return {"X-API-Key": f"key-{who}", **extra}


def test_submit_replay_conflict_and_poll(api):
    body = {"question": "肺炎有哪些症状"}
    first = api.http.post("/api/v1/qa/rag/jobs", json=body, headers=H(**{"Idempotency-Key": "client-key-0001"}))
    assert first.status_code == 202 and first.json()["created"] and first.headers["location"] == first.json()["status_url"]
    again = api.http.post("/api/v1/qa/rag/jobs", json=body, headers=H(**{"Idempotency-Key": "client-key-0001"}))
    assert again.status_code == 200 and not again.json()["created"] and again.json()["job_id"] == first.json()["job_id"]
    clash = api.http.post("/api/v1/qa/rag/jobs", json={"question": "高血压怎么办"},
                          headers=H(**{"Idempotency-Key": "client-key-0001"}))
    assert clash.status_code == 409
    bad = api.http.post("/api/v1/qa/rag/jobs", json=body, headers=H(**{"Idempotency-Key": "x"}))
    assert bad.status_code == 422
    url = first.json()["status_url"]
    assert api.http.get(url, headers=H()).json()["status"] == "queued"
    api.queue.run_once("w", lambda p: {"answerable": True, "answer": "x"}, block_ms=0)
    done = api.http.get(url, headers=H()).json()
    assert done["status"] == "done" and done["result"]["answer"] == "x"
    assert api.http.get(url, headers=H("bob")).status_code == 404            # not your job
    assert api.http.get("/api/v1/qa/rag/jobs/not-a-job-id", headers=H()).status_code == 422


def test_full_queue_returns_503_with_retry_after(api):
    codes = [api.http.post("/api/v1/qa/rag/jobs", json={"question": f"问题编号{i}"}, headers=H()).status_code
             for i in range(5)]
    assert codes == [202, 202, 202, 503, 503]
    assert api.http.post("/api/v1/qa/rag/jobs", json={"question": "问题编号9"}, headers=H()).headers["retry-after"] == "30"


def test_jobs_refuse_instead_of_silently_using_memory_when_redis_is_not_configured(monkeypatch):
    set_kv(ResilientKV(None, MemoryKV()))
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(api_keys=""))
    job_routes.reset_queue()
    response = TestClient(app).post("/api/v1/qa/rag/jobs", json={"question": "肺炎有哪些症状"})
    assert response.status_code == 503 and "REDIS_URL" in response.json()["detail"]


# ------------------------------------ worker handler ------------------------------------ #

import httpx  # noqa: E402
import openai  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from src import worker  # noqa: E402
from src.observability import TracedLLM  # noqa: E402
from tests.test_backend_context import Script, kb  # noqa: E402,F401


def test_worker_answers_like_the_sync_route_and_shares_its_cache(kb, monkeypatch):
    model = Script(AIMessage(content='{"answer":"资料列出咳嗽[E1]。"}'))
    settings = qa_routes.get_settings()
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(worker, "get_medical_kg", lambda: kb)
    monkeypatch.setattr(worker, "get_chat_model", lambda **kw: TracedLLM(model))
    first = worker.rag_handler({"question": "肺炎有哪些症状"})
    second = worker.rag_handler({"question": "肺炎有哪些症状"})
    assert first["answerable"] and first["citations"][0]["id"] == "E1" and first["cache"] == "miss"
    assert second["cache"] == "hit" and len(model.calls) == 1
    sync = TestClient(app)
    monkeypatch.setattr(qa_routes, "get_chat_model", lambda **kw: TracedLLM(model))
    assert sync.post("/api/v1/qa/rag", json={"question": "肺炎有哪些症状"}).json()["cache"] == "hit"


class Failing:
    def __init__(self, exc):
        self.exc = exc

    def invoke(self, messages):
        raise self.exc

    def bind_tools(self, tools):
        return self


@pytest.mark.parametrize("exc, retryable", [
    (openai.APIConnectionError(request=httpx.Request("POST", "http://upstream")), True),
    (openai.AuthenticationError("bad key", response=httpx.Response(401, request=httpx.Request("POST", "http://u")),
                                body=None), False),
])
def test_worker_maps_llm_errors_to_retry_or_final(kb, monkeypatch, exc, retryable):
    settings = qa_routes.get_settings()
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(worker, "get_medical_kg", lambda: kb)
    monkeypatch.setattr(worker, "get_chat_model", lambda **kw: TracedLLM(Failing(exc)))
    if retryable:
        with pytest.raises(RetryableJobError):
            worker.rag_handler({"question": "肺炎有哪些症状"})
    else:
        with pytest.raises(openai.AuthenticationError):
            worker.rag_handler({"question": "肺炎有哪些症状"})
