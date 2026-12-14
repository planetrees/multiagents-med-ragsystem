"""Small key-value layer: Redis when configured, in-process memory otherwise.

Every Redis call is time-boxed. After a failure the client is skipped for
``redis_retry_after`` seconds (circuit breaker) and the in-process store answers
instead, with a metric so the degradation is visible. Memory fallback is per
replica: it keeps one instance correct, it does not make replicas agree.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import structlog

from ..config.settings import get_settings
from ..observability import metrics

logger = structlog.get_logger(__name__)

metrics.describe("redis_fallback_total", "Calls served by the in-process fallback because Redis failed or was skipped")

_RELEASE = (
    "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0"
)


class MemoryKV:
    """TTL store with bounded size; the clock is injectable for tests."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, max_items: int = 5000):
        self._clock, self._max = clock, max_items
        self._data: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def _live(self, key: str):
        item = self._data.get(key)
        if item and item[0] > self._clock():
            return item
        self._data.pop(key, None)
        return None

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._live(key)
            return item[1] if item else None

    def setex(self, key: str, ttl: float, value: str) -> None:
        with self._lock:
            if len(self._data) >= self._max:
                now = self._clock()
                for k in [k for k, (exp, _) in self._data.items() if exp <= now]:
                    del self._data[k]
                while len(self._data) >= self._max:  # still full: evict the soonest to expire
                    del self._data[min(self._data, key=lambda k: self._data[k][0])]
            self._data[key] = (self._clock() + ttl, value)

    def acquire(self, key: str, token: str, ttl: float) -> bool:
        with self._lock:
            if self._live(key):
                return False
            self._data[key] = (self._clock() + ttl, token)
            return True

    def release(self, key: str, token: str) -> None:
        with self._lock:
            item = self._live(key)
            if item and item[1] == token:
                del self._data[key]

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)


class RedisKV:
    """Redis with the same operations. Raises redis errors; ResilientKV handles them."""

    def __init__(self, client):
        self.client = client
        self._release = client.register_script(_RELEASE)

    def get(self, key: str) -> str | None:
        return self.client.get(key)

    def setex(self, key: str, ttl: float, value: str) -> None:
        self.client.set(key, value, px=max(1, int(ttl * 1000)))

    def acquire(self, key: str, token: str, ttl: float) -> bool:
        return bool(self.client.set(key, token, nx=True, px=max(1, int(ttl * 1000))))

    def release(self, key: str, token: str) -> None:
        self._release(keys=[key], args=[token])  # compare-and-delete: never free another holder's lock

    def delete(self, key: str) -> None:
        self.client.delete(key)


class ResilientKV:
    def __init__(self, primary: RedisKV | None, fallback: MemoryKV, *, retry_after: float = 15.0,
                 clock: Callable[[], float] = time.monotonic):
        self.primary, self.fallback = primary, fallback
        self._retry_after, self._clock = retry_after, clock
        self._skip_until = 0.0

    @property
    def backend(self) -> str:
        if self.primary is None:
            return "memory"
        return "memory-fallback" if self._clock() < self._skip_until else "redis"

    def guard(self, op: str, primary_fn: Callable, fallback_fn: Callable):
        """Run ``primary_fn(redis_kv)``; on any failure open the breaker and run ``fallback_fn()``."""
        if self.primary is not None and self._clock() >= self._skip_until:
            try:
                return primary_fn(self.primary)
            except Exception as exc:  # noqa: BLE001 - any client/network failure degrades, never raises
                self._skip_until = self._clock() + self._retry_after
                logger.warning("redis.unavailable", op=op, error_type=type(exc).__name__)
        if self.primary is not None:
            metrics.inc("redis_fallback_total", op=op)
        return fallback_fn()

    def _call(self, op: str, *args):
        return self.guard(op, lambda p: getattr(p, op)(*args), lambda: getattr(self.fallback, op)(*args))

    def get(self, key):
        return self._call("get", key)

    def setex(self, key, ttl, value):
        return self._call("setex", key, ttl, value)

    def acquire(self, key, token, ttl):
        return self._call("acquire", key, token, ttl)

    def release(self, key, token):
        return self._call("release", key, token)

    def delete(self, key):
        return self._call("delete", key)

    def ping(self) -> bool:
        if self.primary is None:
            return True
        try:
            return bool(self.primary.client.ping())
        except Exception:  # noqa: BLE001
            return False


def make_client(url: str, timeout: float):
    import redis

    return redis.Redis.from_url(url, socket_timeout=timeout, socket_connect_timeout=timeout,
                                decode_responses=True, health_check_interval=30)


_kv: ResilientKV | None = None
_lock = threading.Lock()


def get_kv() -> ResilientKV:
    global _kv
    with _lock:
        if _kv is None:
            settings = get_settings()
            primary = RedisKV(make_client(settings.redis_url, settings.redis_timeout)) if settings.redis_url else None
            _kv = ResilientKV(primary, MemoryKV(), retry_after=settings.redis_retry_after)
        return _kv


def set_kv(kv: ResilientKV | None) -> None:
    """Install or clear the shared store (tests, reconfiguration)."""
    global _kv
    with _lock:
        _kv = kv
