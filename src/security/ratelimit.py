"""Per-principal sliding-window rate limiters.

``SlidingWindowLimiter`` is in-process (one replica). ``RedisSlidingWindowLimiter``
shares the window across replicas with one atomic Lua script and degrades to a
local limiter if Redis is unavailable: it never fails open.
"""

from __future__ import annotations

import collections
import threading
import time
import uuid
from typing import Callable

from ..observability import metrics

metrics.describe("rate_limit_checks_total", "Rate-limit decisions by backend")


class SlidingWindowLimiter:
    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic):
        if limit < 1 or window <= 0:
            raise ValueError("limit must be >= 1 and window > 0")
        self.limit, self.window, self._clock = limit, window, clock
        self._hits: dict[str, collections.deque] = {}
        self._lock = threading.Lock()
        self._last_sweep = clock()

    def allow(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds). Rejected calls are not counted."""
        now = self._clock()
        with self._lock:
            q = self._hits.setdefault(key, collections.deque())
            while q and q[0] <= now - self.window:
                q.popleft()
            allowed = len(q) < self.limit
            if allowed:
                q.append(now)
                retry = 0
            else:
                retry = max(1, int(q[0] + self.window - now + 0.999))
            if now - self._last_sweep > self.window:  # drop idle principals so the map cannot grow forever
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - self.window]:
                    del self._hits[k]
                self._last_sweep = now
            return allowed, retry


# KEYS[1] sorted set of request ids scored by Redis time (ms); ARGV: window ms, limit, unique member.
# Trimming, counting and admitting happen in one script, so replicas cannot over-admit between steps.
# Time comes from the Redis server, not the web hosts, so clock skew between replicas is irrelevant.
_SCRIPT = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local window = tonumber(ARGV[1])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[2]) then
  redis.call('ZADD', KEYS[1], now, ARGV[3])
  redis.call('PEXPIRE', KEYS[1], window)
  return 0
end
local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
return math.max(1, math.ceil((tonumber(oldest[2]) + window - now) / 1000))
"""


class RedisSlidingWindowLimiter:
    """Same ``allow(key) -> (allowed, retry_after)`` contract as the local limiter."""

    def __init__(self, kv, limit: int, window: float = 60.0, prefix: str = "medweave"):
        if limit < 1 or window <= 0:
            raise ValueError("limit must be >= 1 and window > 0")
        self.limit, self.window, self._prefix, self._kv = limit, window, prefix, kv
        # Fallback keeps this replica bounded; limits are per replica while Redis is down.
        self._local = SlidingWindowLimiter(limit, window)
        self._scripts: dict[int, object] = {}

    def _remote(self, primary, key: str) -> tuple[bool, int]:
        script = self._scripts.get(id(primary))
        if script is None:
            script = self._scripts[id(primary)] = primary.client.register_script(_SCRIPT)
        retry = int(script(keys=[f"{self._prefix}:rl:{key}"],
                           args=[int(self.window * 1000), self.limit, uuid.uuid4().hex]))
        metrics.inc("rate_limit_checks_total", backend="redis")
        return retry == 0, retry

    def _local_allow(self, key: str) -> tuple[bool, int]:
        metrics.inc("rate_limit_checks_total", backend="memory")
        return self._local.allow(key)

    def allow(self, key: str) -> tuple[bool, int]:
        return self._kv.guard("rate_limit", lambda p: self._remote(p, key), lambda: self._local_allow(key))
