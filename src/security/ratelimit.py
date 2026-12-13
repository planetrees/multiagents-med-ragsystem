"""Per-principal sliding-window rate limiter (single process; use Redis for multi-replica)."""

from __future__ import annotations

import collections
import threading
import time
from typing import Callable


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
