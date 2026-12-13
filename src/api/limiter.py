"""Concurrency gate: cap how many pipeline runs hit the LLM at once.

Each /analyze request makes ~5 sequential LLM calls. Without a cap, a traffic
burst turns into a burst of upstream calls, the vendor answers 429, and every
SDK retry makes it worse. The gate is a counting semaphore (N permits):
a request takes a permit before running and returns it afterwards; if no permit
frees up within ``wait_timeout`` seconds we reject quickly (load shedding)
instead of letting requests pile up.
"""

from __future__ import annotations
import math
import random
import threading
import time
from contextlib import contextmanager


def suggest_permits(
    upstream_rpm: float,
    calls_per_pipeline: float,
    pipeline_seconds: float,
    safety: float = 0.8,
    instances: int = 1,
) -> int:
    """How many pipelines may run at once without exceeding the upstream RPM limit.

    Little's law: concurrency L = throughput (lambda) x time in system (W).
      usable RPM per instance = upstream_rpm * safety / instances
      max pipelines per minute = usable RPM / calls_per_pipeline
      L = pipelines_per_second * pipeline_seconds
    Rounded DOWN (never exceed the limit), but at least 1.

    `calls_per_pipeline` should be the *measured average* including repair /
    replan rounds (more than the nominal 5); `safety` leaves room for SDK retries,
    window burstiness and other users of the same key.
    """
    if upstream_rpm <= 0 or calls_per_pipeline <= 0 or pipeline_seconds <= 0:
        raise ValueError("upstream_rpm, calls_per_pipeline and pipeline_seconds must be > 0")
    if not 0 < safety <= 1:
        raise ValueError("safety must be in (0, 1]")
    if instances < 1:
        raise ValueError("instances must be >= 1")
    usable_rpm = upstream_rpm * safety / instances
    pipelines_per_second = usable_rpm / calls_per_pipeline / 60.0
    return max(1, math.floor(pipelines_per_second * pipeline_seconds))


def expected_load(permits: int, calls_per_pipeline: float, pipeline_seconds: float) -> tuple[float, float]:
    """(pipelines/min, upstream requests/min) when all permits are busy."""
    pipelines_per_min = permits * 60.0 / pipeline_seconds
    return pipelines_per_min, pipelines_per_min * calls_per_pipeline


class Busy(Exception):
    """No permit became available within the wait timeout."""


class ConcurrencyGate:
    def __init__(self, max_concurrent: int, wait_timeout: float):
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.max_concurrent = max_concurrent
        self.wait_timeout = wait_timeout
        # Bounded: releasing more than acquired raises instead of silently growing capacity.
        self._sem = threading.BoundedSemaphore(max_concurrent)

    @contextmanager
    def slot(self):
        if not self._sem.acquire(timeout=self.wait_timeout):
            raise Busy()
        try:
            yield
        finally:
            self._sem.release()

    # Feedback hooks: a fixed gate ignores them (AdaptiveGate uses them).
    def on_success(self) -> None: ...
    def on_rate_limited(self) -> None: ...


class AdaptiveGate:
    """Concurrency gate whose limit moves with upstream feedback (AIMD).

    AIMD = Additive Increase, Multiplicative Decrease (same idea as TCP congestion
    control): on a real rate-limit signal cut the limit fast (x factor); after a
    streak of clean successes raise it slowly (+1), never above ``max_limit``.

    - Lowering the limit never kills in-flight runs; it only stops admitting new
      ones until ``in_flight < limit``.
    - A cooldown makes a burst of 429s from one in-flight batch count once.
    - Probe back-off: if we keep failing at the same level, the success streak
      needed to climb back to it doubles (max 8x), which damps the saw-tooth.
    - ``jitter`` randomises the cooldown so replicas do not move in lock-step.

    ``try_acquire/release`` are non-blocking so a simulator can drive the gate with
    a fake clock; ``slot()`` is the blocking, thread-safe API used by the routes.
    """

    MAX_PENALTY = 8

    def __init__(
        self,
        max_limit: int,
        wait_timeout: float,
        *,
        min_limit: int = 1,
        decrease_factor: float = 0.5,
        increase_after: int = 20,
        cooldown: float = 10.0,
        jitter: float = 0.0,
        clock=time.monotonic,
        rng=random.random,
    ):
        if max_limit < 1 or min_limit < 1 or min_limit > max_limit:
            raise ValueError("need 1 <= min_limit <= max_limit")
        if not 0 < decrease_factor < 1:
            raise ValueError("decrease_factor must be in (0, 1)")
        if increase_after < 1 or cooldown < 0 or jitter < 0:
            raise ValueError("increase_after must be >= 1; cooldown/jitter must be >= 0")
        self.max_limit, self.min_limit = max_limit, min_limit
        self.wait_timeout = wait_timeout
        self._factor, self._increase_after = decrease_factor, increase_after
        self._cooldown, self._jitter = cooldown, jitter
        self._clock, self._rng = clock, rng

        self._cond = threading.Condition()
        self.limit = max_limit
        self.in_flight = 0
        self._streak = 0
        self._cooldown_until = float("-inf")
        self._failed_level: int | None = None
        self._penalty = 1
        self.decreases = 0
        self.increases = 0

    @property
    def max_concurrent(self) -> int:  # compatibility with ConcurrencyGate
        return self.max_limit

    # ---- admission ----
    def try_acquire(self) -> bool:
        with self._cond:
            if self.in_flight >= self.limit:
                return False
            self.in_flight += 1
            return True

    def release(self) -> None:
        with self._cond:
            if self.in_flight <= 0:
                raise RuntimeError("release without acquire")
            self.in_flight -= 1
            self._cond.notify()

    @contextmanager
    def slot(self):
        deadline = time.monotonic() + self.wait_timeout
        with self._cond:
            while self.in_flight >= self.limit:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Busy()
                self._cond.wait(remaining)
            self.in_flight += 1
        try:
            yield
        finally:
            self.release()

    # ---- feedback ----
    def on_rate_limited(self) -> None:
        """A genuine 'slow down' from upstream (NOT quota exhaustion)."""
        with self._cond:
            self._streak = 0
            now = self._clock()
            if now < self._cooldown_until:
                return  # already reacted to this burst
            before = self.limit
            after = max(self.min_limit, math.floor(before * self._factor))
            self._cooldown_until = now + self._cooldown * (1 + self._jitter * self._rng())
            if after >= before:
                return  # already at the floor
            if self._failed_level == before:
                self._penalty = min(self._penalty * 2, self.MAX_PENALTY)
            else:
                self._penalty = 1
            self._failed_level = before
            self.limit = after
            self.decreases += 1

    def on_success(self) -> None:
        """One clean pipeline run."""
        with self._cond:
            if self.limit >= self.max_limit:
                self._streak = 0
                return
            self._streak += 1
            nxt = self.limit + 1
            needed = self._increase_after
            if self._failed_level is not None and nxt >= self._failed_level:
                needed *= self._penalty  # climbing back to a level that failed before
            if self._streak >= needed:
                self.limit = nxt
                self._streak = 0
                self.increases += 1
                if self._failed_level is not None and nxt > self._failed_level:
                    self._failed_level, self._penalty = None, 1  # passed it: forget
                self._cond.notify_all()

    def snapshot(self) -> dict:
        with self._cond:
            return {"limit": self.limit, "max_limit": self.max_limit, "in_flight": self.in_flight,
                    "decreases": self.decreases, "increases": self.increases, "streak": self._streak}
