"""Redis Streams job queue: idempotent submit, at-least-once delivery, bounded retry, dead letters.

Why a queue at all: a slow or rate-limited model should not hold an HTTP connection. The API
accepts a job (202), a worker process answers it, the client polls ``GET /jobs/{id}``.

Delivery model (be precise about it)
  * Delivery is **at-least-once**. A worker that dies after the model call but before the ack makes
    the job run again. The handler here is read-only (retrieve + generate), so a repeat costs tokens,
    not correctness. A handler with side effects needs its own idempotency key.
  * Submit is **idempotent**: the same ``Idempotency-Key`` from the same principal returns the same job;
    the same key with a different body is a conflict, not a silent overwrite.
  * Every state change that touches more than one key runs in one Lua script, so a crash cannot leave a
    job in the stream and in the delayed set at the same time, or acked without a result.
  * Retry: exponential backoff in a delayed ZSET (a stream has no delay). ``attempts`` counts deliveries,
    so a job that kills its worker is reclaimed and still ends in the DLQ after ``max_attempts``.
  * Not here: exactly-once, ordering guarantees, Kafka-style partitions/replay, multi-datacenter.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import uuid
from dataclasses import dataclass
from typing import Callable

import structlog

from ..observability import metrics

logger = structlog.get_logger(__name__)

metrics.describe("jobs_submitted_total", "Job submissions by result (created, duplicate, rejected)")
metrics.describe("jobs_finished_total", "Job outcomes (done, retry, dead)")

GROUP = "workers"

# KEYS: idem, job, stream, delayed ; ARGV: job_id, request_hash, principal, payload, ttl, now_ms, max_backlog
_SUBMIT = """
local existing = redis.call('GET', KEYS[1])
if existing then
  local sep = string.find(existing, '|', 1, true)
  local same = 0
  if string.sub(existing, sep + 1) == ARGV[2] then same = 1 end
  return {0, string.sub(existing, 1, sep - 1), same}
end
if redis.call('XLEN', KEYS[3]) + redis.call('ZCARD', KEYS[4]) >= tonumber(ARGV[7]) then
  return {-1, '', 0}
end
redis.call('SET', KEYS[1], ARGV[1] .. '|' .. ARGV[2], 'EX', ARGV[5])
redis.call('HSET', KEYS[2], 'status', 'queued', 'attempts', 0, 'principal', ARGV[3],
           'payload', ARGV[4], 'created_ms', ARGV[6], 'error', '', 'result', '')
redis.call('EXPIRE', KEYS[2], ARGV[5])
redis.call('XADD', KEYS[3], '*', 'job_id', ARGV[1])
return {1, ARGV[1], 1}
"""

# KEYS: job, stream, dlq ; ARGV: group, msg_id, status(done|dead), result, error, ttl, job_id, now_ms
_FINISH = """
local cur = redis.call('HGET', KEYS[1], 'status')
if cur == 'done' or cur == 'dead' or not cur then
  redis.call('XACK', KEYS[2], ARGV[1], ARGV[2]); redis.call('XDEL', KEYS[2], ARGV[2])
  return 0
end
redis.call('HSET', KEYS[1], 'status', ARGV[3], 'result', ARGV[4], 'error', ARGV[5], 'finished_ms', ARGV[8])
redis.call('EXPIRE', KEYS[1], ARGV[6])
if ARGV[3] == 'dead' then
  redis.call('XADD', KEYS[3], 'MAXLEN', '~', 1000, '*', 'job_id', ARGV[7], 'error', ARGV[5])
end
redis.call('XACK', KEYS[2], ARGV[1], ARGV[2]); redis.call('XDEL', KEYS[2], ARGV[2])
return 1
"""

# KEYS: job, stream, delayed ; ARGV: group, msg_id, job_id, due_ms, error
_RETRY = """
if redis.call('EXISTS', KEYS[1]) == 1 then
  redis.call('HSET', KEYS[1], 'status', 'retrying', 'error', ARGV[5])
  redis.call('ZADD', KEYS[3], ARGV[4], ARGV[3])
end
redis.call('XACK', KEYS[2], ARGV[1], ARGV[2]); redis.call('XDEL', KEYS[2], ARGV[2])
return 1
"""

# KEYS: delayed, stream ; ARGV: now_ms, limit
_PROMOTE = """
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, ARGV[2])
for _, id in ipairs(due) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('XADD', KEYS[2], '*', 'job_id', id)
end
return #due
"""


class RetryableJobError(Exception):
    """Raised by a handler for a transient failure; ``delay`` overrides the backoff (e.g. Retry-After)."""

    def __init__(self, reason: str, delay: float | None = None):
        super().__init__(reason)
        self.reason, self.delay = reason, delay


class QueueFull(Exception):
    pass


class IdempotencyConflict(Exception):
    pass


@dataclass(frozen=True)
class Submitted:
    job_id: str
    created: bool


class JobQueue:
    def __init__(self, client, prefix: str = "medweave", *, max_attempts: int = 3, backoff: float = 2.0,
                 visibility: float = 60.0, ttl: int = 3600, max_backlog: int = 200,
                 clock: Callable[[], float] = time.time, jitter: Callable[[], float] = random.random):
        self.client, self.max_attempts, self.backoff = client, max_attempts, backoff
        self.visibility, self.ttl, self.max_backlog = visibility, ttl, max_backlog
        self._clock, self._jitter = clock, jitter
        self.stream, self.dlq, self.delayed = f"{prefix}:jobs:stream", f"{prefix}:jobs:dlq", f"{prefix}:jobs:delayed"
        self._prefix = prefix
        self._submit = client.register_script(_SUBMIT)
        self._finish = client.register_script(_FINISH)
        self._retry = client.register_script(_RETRY)
        self._promote = client.register_script(_PROMOTE)
        self._group_ready = False

    def _job_key(self, job_id: str) -> str:
        return f"{self._prefix}:job:{job_id}"

    def _now_ms(self) -> int:
        return int(self._clock() * 1000)

    def ensure_group(self) -> None:
        if self._group_ready:
            return
        try:
            self.client.xgroup_create(self.stream, GROUP, id="0", mkstream=True)
        except Exception as exc:  # noqa: BLE001 - BUSYGROUP means another worker created it first
            if "BUSYGROUP" not in str(exc):
                raise
        self._group_ready = True

    # ------------------------------ producer side ------------------------------ #

    def submit(self, principal: str, payload: dict, idempotency_key: str | None = None) -> Submitted:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        request_hash = hashlib.sha256(body.encode()).hexdigest()[:32]
        job_id = uuid.uuid4().hex
        # Without a client key the job id itself is the key: every call is a new job.
        idem = hashlib.sha256(f"{principal}\0{idempotency_key or job_id}".encode()).hexdigest()[:32]
        code, existing, same = self._submit(
            keys=[f"{self._prefix}:job:idem:{idem}", self._job_key(job_id), self.stream, self.delayed],
            args=[job_id, request_hash, principal, body, self.ttl, self._now_ms(), self.max_backlog])
        if code == -1:
            metrics.inc("jobs_submitted_total", result="rejected")
            raise QueueFull()
        if code == 0:
            if not same:
                raise IdempotencyConflict()
            metrics.inc("jobs_submitted_total", result="duplicate")
            return Submitted(existing, False)
        metrics.inc("jobs_submitted_total", result="created")
        return Submitted(existing, True)

    def get(self, job_id: str, principal: str) -> dict | None:
        """Another principal's job looks exactly like a missing one."""
        data = self.client.hgetall(self._job_key(job_id))
        if not data or data.get("principal") != principal:
            return None
        view = {"job_id": job_id, "status": data["status"], "attempts": int(data["attempts"])}
        if data.get("result"):
            view["result"] = json.loads(data["result"])
        if data.get("error"):
            view["error"] = data["error"]
        return view

    def backlog(self) -> int:
        return int(self.client.xlen(self.stream)) + int(self.client.zcard(self.delayed))

    # ------------------------------ consumer side ------------------------------ #

    def promote_due(self, limit: int = 50) -> int:
        return int(self._promote(keys=[self.delayed, self.stream], args=[self._now_ms(), limit]))

    def _next(self, consumer: str, block_ms: int):
        """A crashed worker's unacked message first, then new work."""
        _, claimed, *_ = self.client.xautoclaim(self.stream, GROUP, consumer, min_idle_time=int(self.visibility * 1000),
                                                start_id="0-0", count=1)
        if claimed:
            return claimed[0]
        read = self.client.xreadgroup(GROUP, consumer, {self.stream: ">"}, count=1, block=block_ms or None)
        return read[0][1][0] if read and read[0][1] else None

    def run_once(self, consumer: str, handler: Callable[[dict], dict], block_ms: int = 1000) -> str | None:
        """Handle at most one job. Returns done / retry / dead / skipped, or None when idle."""
        self.ensure_group()
        self.promote_due()
        entry = self._next(consumer, block_ms)
        if entry is None:
            return None
        msg_id, fields = entry
        job_id, key = fields["job_id"], self._job_key(fields["job_id"])
        data = self.client.hgetall(key)
        if not data or data.get("status") in ("done", "dead"):
            self._finish(keys=[key, self.stream, self.dlq], args=[GROUP, msg_id, "done", "", "", self.ttl, job_id, self._now_ms()])
            return "skipped"  # expired, or a second delivery of a job that already finished
        attempts = int(self.client.hincrby(key, "attempts", 1))
        if attempts > self.max_attempts:  # a poison job that kept killing workers: stop redelivering it
            return self._dead(msg_id, key, job_id, "max_attempts_exceeded")
        self.client.hset(key, "status", "running")
        try:
            result = handler(json.loads(data["payload"]))
        except RetryableJobError as exc:
            if attempts >= self.max_attempts:
                return self._dead(msg_id, key, job_id, f"retries_exhausted:{exc.reason}")
            delay = exc.delay if exc.delay is not None else self.backoff * 2 ** (attempts - 1) * (1 + 0.2 * self._jitter())
            self._retry(keys=[key, self.stream, self.delayed], args=[
                GROUP, msg_id, job_id, self._now_ms() + int(delay * 1000), exc.reason])
            metrics.inc("jobs_finished_total", status="retry")
            logger.info("jobs.retry", job_id=job_id, attempt=attempts, delay_s=round(delay, 2), reason=exc.reason)
            return "retry"
        except Exception as exc:  # noqa: BLE001 - a non-retryable failure goes to the DLQ; only the type is stored
            return self._dead(msg_id, key, job_id, f"failed:{type(exc).__name__}")
        self._finish(keys=[key, self.stream, self.dlq], args=[
            GROUP, msg_id, "done", json.dumps(result, ensure_ascii=False), "", self.ttl, job_id, self._now_ms()])
        metrics.inc("jobs_finished_total", status="done")
        return "done"

    def _dead(self, msg_id, key, job_id, reason) -> str:
        self._finish(keys=[key, self.stream, self.dlq], args=[
            GROUP, msg_id, "dead", "", reason, self.ttl, job_id, self._now_ms()])
        metrics.inc("jobs_finished_total", status="dead")
        logger.warning("jobs.dead", job_id=job_id, reason=reason)
        return "dead"
