"""Offline tests for AIMD adaptive concurrency (fake clock, simulated upstream, no network)."""

import collections
import importlib
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from src.api.limiter import AdaptiveGate, Busy
from src.config import llm_signals

routes = importlib.import_module("src.api.routes")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def gate(max_limit=4, **kw):
    clock = kw.pop("clock", Clock())
    g = AdaptiveGate(max_limit, kw.pop("wait_timeout", 0.05), clock=clock, cooldown=kw.pop("cooldown", 10.0),
                     increase_after=kw.pop("increase_after", 3), **kw)
    return g, clock


# ------------------------------- unit: AIMD rules ------------------------------- #
def test_multiplicative_decrease_halves_down_to_floor():
    g, clock = gate(8)
    for expected in (4, 2, 1, 1):
        g.on_rate_limited()
        clock.t += 100  # outside cooldown
        assert g.limit == expected


def test_cooldown_counts_a_burst_once():
    g, clock = gate(8)
    g.on_rate_limited()
    for _ in range(5):  # five 429s from the same in-flight batch
        clock.t += 1
        g.on_rate_limited()
    assert g.limit == 4 and g.decreases == 1
    clock.t += 20
    g.on_rate_limited()
    assert g.limit == 2


def test_additive_increase_needs_a_clean_streak_and_respects_ceiling():
    g, clock = gate(4, increase_after=3)
    g.on_rate_limited()               # 4 -> 2
    g.on_success(); g.on_success()
    assert g.limit == 2               # streak not long enough
    g.on_success()
    assert g.limit == 3               # +1 only
    for _ in range(30):
        g.on_success()
    assert g.limit == 4               # never above the ceiling


def test_429_resets_the_success_streak():
    g, clock = gate(4, increase_after=3)
    g.on_rate_limited()
    g.on_success(); g.on_success()
    clock.t += 20
    g.on_rate_limited()               # 2 -> 1, streak reset
    g.on_success(); g.on_success()
    assert g.limit == 1


def test_probe_backoff_doubles_streak_needed_at_a_level_that_keeps_failing():
    g, clock = gate(2, increase_after=3)
    g.on_rate_limited()               # 2 -> 1 (failed at 2)
    for _ in range(3):
        g.on_success()
    assert g.limit == 2               # first climb back: base streak (penalty 1)
    clock.t += 20
    g.on_rate_limited()               # failed at 2 again -> penalty 2
    for _ in range(5):
        g.on_success()
    assert g.limit == 1               # 5 < 3*2
    g.on_success()
    assert g.limit == 2


def test_lowering_limit_does_not_kill_in_flight_but_blocks_new():
    g, clock = gate(4)
    assert all(g.try_acquire() for _ in range(4))
    g.on_rate_limited()               # limit 2, in_flight 4
    assert g.limit == 2 and g.in_flight == 4
    assert not g.try_acquire()
    g.release(); g.release()          # in_flight 2 == limit -> still blocked
    assert not g.try_acquire()
    g.release()
    assert g.try_acquire()


def test_slot_times_out_when_full_and_release_wakes_waiter():
    g, _ = gate(1, wait_timeout=0.05)
    with g.slot():
        with pytest.raises(Busy):
            with g.slot():
                pass
    got = []
    g2, _ = gate(1, wait_timeout=2.0)

    def waiter():
        with g2.slot():
            got.append(True)

    with g2.slot():
        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.05)
        assert not got               # blocked while the permit is held
    t.join(timeout=2)
    assert got == [True]


def test_release_without_acquire_is_an_error():
    g, _ = gate(1)
    with pytest.raises(RuntimeError):
        g.release()


@pytest.mark.parametrize("kwargs", [dict(max_limit=0), dict(max_limit=2, min_limit=3),
                                     dict(max_limit=2, decrease_factor=1.0), dict(max_limit=2, increase_after=0)])
def test_bad_config_rejected(kwargs):
    kwargs.setdefault("wait_timeout", 1)
    with pytest.raises(ValueError):
        AdaptiveGate(**kwargs)


def test_jitter_spreads_cooldown_between_replicas():
    clock = Clock()
    a = AdaptiveGate(8, 1, clock=clock, cooldown=10, jitter=0.5, rng=lambda: 0.0)
    b = AdaptiveGate(8, 1, clock=clock, cooldown=10, jitter=0.5, rng=lambda: 1.0)
    a.on_rate_limited(); b.on_rate_limited()
    clock.t = 12                      # a's cooldown (10s) over, b's (15s) not
    a.on_rate_limited(); b.on_rate_limited()
    assert a.limit == 2 and b.limit == 4


# ------------------------------ 429 signal plumbing ------------------------------ #
def _client_returning(status, body=None):
    transport = httpx.MockTransport(lambda req: httpx.Response(status, json=body or {}))
    return llm_signals.build_http_client(transport=transport)


@pytest.fixture
def signal_counter():
    hits = []
    cb = lambda: hits.append(1)  # noqa: E731
    llm_signals.subscribe_rate_limit(cb)
    yield hits
    llm_signals.unsubscribe_rate_limit(cb)


def test_http_hook_announces_plain_429(signal_counter):
    _client_returning(429, {"error": {"code": "rate_limit_exceeded"}}).get("http://x/v1")
    assert signal_counter == [1]


def test_http_hook_ignores_quota_429(signal_counter):
    _client_returning(429, {"error": {"code": "insufficient_quota"}}).get("http://x/v1")
    _client_returning(429, {"error": {"message": "You exceeded your current quota"}}).get("http://x/v1")
    assert signal_counter == []


def test_http_hook_ignores_non_429(signal_counter):
    _client_returning(200).get("http://x/v1")
    _client_returning(503).get("http://x/v1")
    assert signal_counter == []


def test_broken_listener_does_not_break_the_request():
    def boom():
        raise RuntimeError("listener bug")
    llm_signals.subscribe_rate_limit(boom)
    try:
        assert _client_returning(429).get("http://x/v1").status_code == 429
    finally:
        llm_signals.unsubscribe_rate_limit(boom)


def test_routes_build_adaptive_gate_when_enabled(monkeypatch):
    monkeypatch.setattr(routes, "_gate", None)
    s = SimpleNamespace(max_concurrent_analyses=3, analyze_queue_timeout=0.1, retry_after_default=5,
                        upstream_rpm_limit=0, calls_per_pipeline=5.5, pipeline_seconds=15.0, rpm_safety=0.8,
                        service_instances=1, adaptive_concurrency=True, aimd_decrease_factor=0.5,
                        aimd_increase_after=20, aimd_cooldown=10.0, aimd_jitter=0.0)
    monkeypatch.setattr(routes, "get_settings", lambda: s)
    g = routes.get_gate()
    assert isinstance(g, AdaptiveGate) and g.limit == 3 == g.max_limit
    llm_signals.emit_rate_limit()     # wired end-to-end: hook -> gate
    assert g.limit == 1               # floor(3*0.5)=1
    llm_signals.unsubscribe_rate_limit(g.on_rate_limited)


# ------------------- simulation: upstream limit changes 60 -> 30 -> 60 ------------------- #
class SlidingWindowUpstream:
    """Rejects with 429 when more than `rpm` requests landed in the last 60s."""

    def __init__(self):
        self.times = collections.deque()
        self.rpm = 60

    def request(self, now):
        while self.times and self.times[0] <= now - 60:
            self.times.popleft()
        if len(self.times) >= self.rpm:
            return False
        self.times.append(now)
        return True


def simulate(max_limit=4, calls=5, secs=15.0, schedule=((0, 60), (300, 30), (600, 60)), duration=900, dt=0.5,
             gate_cls=AdaptiveGate):
    """Closed-loop load: whenever a permit is free a new pipeline starts. SDK retry: a 429 is retried after 1s."""
    clock = Clock()
    g = gate_cls(max_limit, 1, clock=clock, increase_after=5, cooldown=10, jitter=0)
    up = SlidingWindowUpstream()
    runs = []  # [next_call_time, calls_left]
    log = []   # (t, limit, accepted, rejected) per second
    accepted = rejected = 0
    next_log = 1.0
    t = 0.0
    while t < duration:
        for start, rpm in schedule:
            if t >= start:
                up.rpm = rpm
        while g.try_acquire():
            runs.append([t, calls])
        for run in list(runs):
            if t >= run[0]:
                if up.request(t):
                    accepted += 1
                    run[1] -= 1
                    run[0] = t + secs / calls
                    if run[1] == 0:
                        runs.remove(run)
                        g.release()
                        g.on_success()
                else:
                    rejected += 1
                    g.on_rate_limited()
                    run[0] = t + 1.0
        t += dt
        clock.t = t
        if t >= next_log:
            log.append((t, g.limit, accepted, rejected))
            accepted = rejected = 0
            next_log += 1.0
    return g, log


def window(log, a, b):
    rows = [r for r in log if a <= r[0] < b]
    return {"limit_min": min(r[1] for r in rows), "limit_max": max(r[1] for r in rows),
            "accepted": sum(r[2] for r in rows), "rejected": sum(r[3] for r in rows),
            "limit_end": rows[-1][1]}


def test_simulation_adapts_down_then_recovers():
    g, log = simulate()
    a_early = window(log, 0, 100)
    a_late = window(log, 200, 300)    # phase A tail: limit 60 RPM
    b_early = window(log, 300, 400)   # limit just dropped to 30 RPM
    b_late = window(log, 500, 600)
    c_late = window(log, 800, 900)    # limit back to 60 RPM

    # phase A: ceiling 4 pipelines = ~80 RPM > 60 -> 429s, then it settles lower
    assert a_early["rejected"] > 0
    assert a_late["limit_end"] < 4
    # phase B: upstream halves; controller must go down to the floor and stop hammering
    assert b_late["limit_end"] == 1
    assert b_late["rejected"] < b_early["rejected"] + 1
    assert b_late["accepted"] / 100 * 60 <= 30 + 1   # accepted requests/min stays within 30 RPM
    # phase C: upstream recovers; the limit creeps back up (slowly, not instantly)
    assert c_late["limit_end"] >= 2
    assert c_late["limit_max"] <= 4
    # invariants
    assert all(1 <= r[1] <= 4 for r in log)
    assert g.decreases >= 2 and g.increases >= 1


def test_simulation_rejection_rate_drops_after_adaptation():
    _, log = simulate()
    early = window(log, 0, 120)
    late = window(log, 180, 300)
    early_rate = early["rejected"] / max(1, early["accepted"] + early["rejected"])
    late_rate = late["rejected"] / max(1, late["accepted"] + late["rejected"])
    assert late_rate < early_rate or late["rejected"] == 0


class FixedGate(AdaptiveGate):
    """Control group: same ceiling, but ignores all feedback (= the old fixed semaphore)."""

    def on_rate_limited(self):
        pass

    def on_success(self):
        pass


def test_control_fixed_gate_keeps_hammering_a_30rpm_upstream():
    _, adaptive = simulate()
    _, fixed = simulate(gate_cls=FixedGate)
    a = window(adaptive, 500, 600)
    f = window(fixed, 500, 600)
    assert f["limit_end"] == 4                      # never adapts
    assert f["rejected"] > 5 * max(1, a["rejected"])  # adaptive wastes far fewer requests on 429
