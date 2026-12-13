"""Loopback load tests against a REAL uvicorn server (started in-process so the scripted LLM applies).

Run:  python -m evals.load_test

Scenarios
  1. analyze burst, no admission gate  : every request reaches the (simulated) provider
  2. analyze burst, admission gate     : same burst, excess is shed with 503 + Retry-After
  3. QA throughput                     : authenticated questions on the configured knowledge index
  4. QA per-principal rate limit       : one key hammering the endpoint gets 429 + Retry-After

Honest scope: client and server share one machine and one Python process (GIL), the "provider" is a
sleep + an in-flight cap, and nothing here is a capacity claim for production hardware.
"""

from __future__ import annotations

import importlib
import json
import socket
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import structlog
import uvicorn

from evals.clinical_cases import _case
from evals.rag_templates import NO_ANSWER
from evals.scripted import RAW_TEXT, SlowQuotaLLM, scripted_agents
from src.api.limiter import ConcurrencyGate

RESULTS = Path(__file__).parent / "results"
routes = importlib.import_module("src.api.routes")
qa = importlib.import_module("src.api.qa_routes")
auth = importlib.import_module("src.security.auth")
main_mod = importlib.import_module("src.api.main")


def _drop(logger, method, event):
    raise structlog.DropEvent


class Server:
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cfg = uvicorn.Config(main_mod.app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="on")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 20
        while not self.server.started and time.time() < deadline:
            time.sleep(0.05)
        if not self.server.started:
            raise RuntimeError("uvicorn did not start")
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * q))], 1)


def analyze_burst(base: str, *, permits: int, burst: int, waves: int, delay: float, cap: int,
                  wait: float = 0.5) -> dict:
    routes._gate = ConcurrencyGate(permits, wait)
    SlowQuotaLLM.configure(delay, cap)
    scripts = _case("load", "clean")["scripts"]

    # One shared client: building an httpx.Client per request loads the CA bundle (tens of ms of CPU each),
    # which under 40 threads showed up as seconds of fake "server latency" in a first version of this test.
    client = httpx.Client(timeout=60, trust_env=False, headers={"X-API-Key": "load-key"},
                          limits=httpx.Limits(max_connections=burst * 2))

    def one(_):
        t = time.perf_counter()
        r = client.post(f"{base}/api/v1/clinical/analyze", json={"patient_description": RAW_TEXT})
        return r.status_code, (time.perf_counter() - t) * 1000, r.headers.get("retry-after")

    rows = []
    with scripted_agents(scripts, factory=SlowQuotaLLM):
        for _ in range(waves):
            with ThreadPoolExecutor(burst) as pool:
                rows += list(pool.map(one, range(burst)))
            time.sleep(0.3)
    client.close()
    codes = Counter(code for code, _, _ in rows)
    ok = [ms for code, ms, _ in rows if code == 200]
    shed = [ms for code, ms, _ in rows if code == 503]
    return {
        "permits": permits, "queue_wait_s": wait, "requests": len(rows), "status_codes": dict(sorted(codes.items())),
        "upstream_429_hits": SlowQuotaLLM.upstream_429, "peak_inflight_llm_calls": SlowQuotaLLM.peak,
        "provider_cap": cap,
        "success_rate": round(len(ok) / len(rows), 4),
        "p50_ms_200": _pct(ok, 0.5), "p95_ms_200": _pct(ok, 0.95),
        "p95_ms_503": _pct(shed, 0.95),
        "retry_after_present_on_503": all(h for code, _, h in rows if code == 503) if shed else None,
    }


def qa_throughput(base: str, *, total: int, workers: int) -> dict:
    from src.services.medical_kg import get_medical_kg

    kg = get_medical_kg()  # warm the configured index before measuring
    names = sorted(kg.diseases)[::max(1, len(kg.diseases) // 300)][:300]
    pool_q = []
    for i, d in enumerate(names):
        pool_q += [f"{d}有哪些症状", f"{d}挂什么科", f"{d}要治多久"]
        if i % 3 == 0:
            pool_q.append("发热，咳嗽，胸痛可能是什么病")
    pool_q += NO_ANSWER
    questions = [pool_q[i % len(pool_q)] for i in range(total)]
    headers = {"X-API-Key": "load-key"}

    def one(q):
        t = time.perf_counter()
        r = client.post(f"{base}/api/v1/qa/knowledge", json={"question": q}, headers=headers)
        return r.status_code, (time.perf_counter() - t) * 1000

    limits = httpx.Limits(max_connections=workers * 2, max_keepalive_connections=workers * 2)
    with httpx.Client(timeout=30, limits=limits, trust_env=False) as client:
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one, questions))
        wall = time.perf_counter() - start
    lat = [ms for code, ms in rows if code == 200]
    return {
        "diseases": kg.disease_count, "requests": total, "client_threads": workers, "wall_seconds": round(wall, 2),
        "qps": round(total / wall, 1), "status_codes": dict(sorted(Counter(c for c, _ in rows).items())),
        "p50_ms": _pct(lat, 0.5), "p95_ms": _pct(lat, 0.95), "p99_ms": _pct(lat, 0.99),
        "mean_ms": round(statistics.fmean(lat), 1),
    }


def qa_rate_limit(base: str, *, limit: int, attempts: int) -> dict:
    qa.reset_limiter()
    qa.get_settings = lambda: SimpleNamespace(qa_rate_limit_per_min=limit)  # noqa: E731
    rows = []
    with httpx.Client(timeout=30, trust_env=False) as c:
        for _ in range(attempts):
            r = c.post(f"{base}/api/v1/qa/knowledge", json={"question": "肺炎有哪些症状"},
                       headers={"X-API-Key": "load-key"})
            rows.append((r.status_code, r.headers.get("retry-after")))
        other = c.post(f"{base}/api/v1/qa/knowledge", json={"question": "肺炎有哪些症状"},
                       headers={"X-API-Key": "other-tenant"})
    codes = Counter(code for code, _ in rows)
    return {"limit_per_min": limit, "attempts": attempts, "status_codes": dict(sorted(codes.items())),
            "retry_after_on_429": all(h for code, h in rows if code == 429),
            "other_principal_status": other.status_code}


def run() -> dict:
    structlog.configure(processors=[_drop])
    real_get_settings = qa.get_settings
    real_auth_settings = auth.get_settings
    auth.get_settings = lambda: SimpleNamespace(api_keys="load-key,other-tenant")  # noqa: E731
    qa.get_settings = lambda: SimpleNamespace(qa_rate_limit_per_min=10**7)  # noqa: E731
    report: dict = {}
    try:
        with Server() as base:
            report["analyze_no_gate"] = analyze_burst(base, permits=1000, burst=40, waves=3, delay=0.1, cap=6)
            report["analyze_with_gate"] = analyze_burst(base, permits=4, burst=40, waves=3, delay=0.1, cap=6)
            report["analyze_gate_patient"] = analyze_burst(base, permits=4, burst=40, waves=3, delay=0.1, cap=6, wait=2.0)
            report["qa_throughput"] = qa_throughput(base, total=6000, workers=32)
            report["qa_rate_limit"] = qa_rate_limit(base, limit=120, attempts=150)
    finally:
        qa.get_settings, auth.get_settings = real_get_settings, real_auth_settings
        qa.reset_limiter()
        structlog.reset_defaults()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "load_test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "load_test.md").write_text(render_md(report), encoding="utf-8")
    return report


def render_md(r: dict) -> str:
    arms = [("无闸门", r["analyze_no_gate"]), ("闸门 4 permits / 等 0.5s", r["analyze_with_gate"]),
            ("闸门 4 permits / 等 2s", r["analyze_gate_patient"])]
    q, rl = r["qa_throughput"], r["qa_rate_limit"]

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(a) for _, a in arms) + " |"

    L = ["# 压测（本机回环，真实 uvicorn；非容量承诺）", "",
         "## /clinical/analyze 突发流量：准入闸门 vs 无闸门",
         "（模拟上游：每次 LLM 调用 100ms、单请求 4 次调用约 0.41s；供应商并发上限 6，超限返回 429；3 波 × 40 并发）", "",
         "| 指标 | " + " | ".join(n for n, _ in arms) + " |", "|---|" + "---|" * len(arms),
         row("HTTP 状态码分布", lambda a: str(a["status_codes"])),
         row("打到上游被 429 的次数", lambda a: str(a["upstream_429_hits"])),
         row("上游并发峰值（上限 6）", lambda a: str(a["peak_inflight_llm_calls"])),
         row("成功率", lambda a: f"{a['success_rate'] * 100:.1f}%"),
         row("成功请求 P50 / P95 (ms)", lambda a: f"{a['p50_ms_200']} / {a['p95_ms_200']}"),
         row("被拒请求 P95 (ms)", lambda a: str(a["p95_ms_503"])),
         row("503 均带 Retry-After", lambda a: str(a["retry_after_present_on_503"])), "",
         "## /qa/knowledge 吞吐（当前知识库，带 API Key）", "",
         f"- {q['requests']} 请求 / {q['client_threads']} 并发线程 / {q['wall_seconds']}s → **{q['qps']} QPS**；"
         f"状态码 {q['status_codes']}（422 = 单字问题被入参校验拒绝，属预期）",
         f"- 延迟 P50 {q['p50_ms']} ms，P95 {q['p95_ms']} ms，P99 {q['p99_ms']} ms（含 HTTP 往返与鉴权/限流/metrics）", "",
         "## /qa/knowledge 每主体限流", "",
         f"- 限额 {rl['limit_per_min']}/min，连续 {rl['attempts']} 次：{rl['status_codes']}；429 均带 Retry-After：{rl['retry_after_on_429']}；"
         f"另一主体仍可访问：{rl['other_principal_status']}", "",
         "## 局限", "",
         "- 客户端与服务端同机同进程（GIL 互相抢占），QPS 偏保守；",
         "- 「上游」是 sleep + 并发上限的模拟，不是真实 LLM 供应商；",
         "- 40 并发 vs 4 permits 是刻意制造的 10 倍过载：闸门保护的是上游配额与可预期的失败方式，并不能凭空增加吞吐；",
         "- 单 worker：闸门、限流、SQLite 检查点都是进程内状态，多副本需迁到共享存储。", ""]
    return "\n".join(L)

if __name__ == "__main__":
    run()
    print((RESULTS / "load_test.md").read_text(encoding="utf-8"))
