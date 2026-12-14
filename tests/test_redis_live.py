"""Same guarantees against a real Redis server. Skipped unless one is provided:

    docker run -d -p 127.0.0.1:6390:6379 redis:7-alpine
    $env:MEDWEAVE_TEST_REDIS_URL = "redis://127.0.0.1:6390/0"
"""

import os
import threading
import time
import uuid

import pytest

from src.security import RedisSlidingWindowLimiter
from src.services.answer_cache import get_or_compute
from src.services.kv import MemoryKV, RedisKV, ResilientKV, make_client

URL = os.environ.get("MEDWEAVE_TEST_REDIS_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="set MEDWEAVE_TEST_REDIS_URL to run against a real Redis")


@pytest.fixture
def prefix():
    name = f"test-{uuid.uuid4().hex[:8]}"
    yield name
    client = make_client(URL, 1.0)
    for key in client.scan_iter(f"{name}:*"):
        client.delete(key)


def real_kv(**kw):
    return ResilientKV(RedisKV(make_client(URL, 0.5)), MemoryKV(), **kw)


def test_two_replicas_share_one_window_under_concurrency(prefix):
    limiters = [RedisSlidingWindowLimiter(real_kv(), 10, 60, prefix) for _ in range(2)]
    results, barrier = [], threading.Barrier(40)

    def hit(i):
        barrier.wait()
        results.append(limiters[i % 2].allow("caller")[0])

    threads = [threading.Thread(target=hit, args=(i,)) for i in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count(True) == 10                    # not 20: the window is shared, not per replica
    allowed, retry = limiters[0].allow("caller")
    assert not allowed and 1 <= retry <= 60


def test_window_slides_on_redis_server_time(prefix):
    limiter = RedisSlidingWindowLimiter(real_kv(), 2, 1.0, prefix)
    assert [limiter.allow("p")[0] for _ in range(3)] == [True, True, False]
    time.sleep(1.2)
    assert limiter.allow("p")[0] is True


def test_lock_and_ttl(prefix):
    kv = real_kv()
    assert kv.acquire(f"{prefix}:l", "a", 5) and not kv.acquire(f"{prefix}:l", "b", 5)
    kv.release(f"{prefix}:l", "b")
    assert not kv.acquire(f"{prefix}:l", "b", 5)
    kv.release(f"{prefix}:l", "a")
    assert kv.acquire(f"{prefix}:l", "b", 5)
    kv.setex(f"{prefix}:v", 0.3, "x")
    assert kv.get(f"{prefix}:v") == "x"
    time.sleep(0.5)
    assert kv.get(f"{prefix}:v") is None


def test_single_flight_across_clients(prefix):
    calls, status = [], []
    started = threading.Event()

    def slow():
        calls.append(1)
        started.set()
        time.sleep(0.4)
        return {"answerable": True, "citations": [1]}

    def run():
        status.append(get_or_compute(real_kv(), f"{prefix}:hot", slow, ttl=30, wait=5,
                                     cacheable=lambda r: True)[1])

    leader = threading.Thread(target=run)
    leader.start()
    started.wait()
    followers = [threading.Thread(target=run) for _ in range(5)]   # separate connections, as separate replicas
    [t.start() for t in followers]
    [t.join() for t in [leader, *followers]]
    assert len(calls) == 1 and sorted(status) == ["coalesced"] * 5 + ["miss"]


def test_unreachable_server_degrades_instead_of_failing(prefix):
    dead = ResilientKV(RedisKV(make_client("redis://127.0.0.1:1/0", 0.2)), MemoryKV(), retry_after=60)
    limiter = RedisSlidingWindowLimiter(dead, 2, 60, prefix)
    assert [limiter.allow("p")[0] for _ in range(3)] == [True, True, False]
    assert dead.backend == "memory-fallback" and dead.ping() is False
