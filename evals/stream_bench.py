"""SSE streaming vs blocking, measured on a REAL uvicorn server with a *simulated* upstream model.

The upstream is a stub: ``PREFILL`` seconds before the first token, then one chunk every ``PER_CHUNK``
seconds. So the numbers below show what the *gateway* does with a given model speed (time to first
visible text, permit lifetime, cancellation); they say nothing about a real provider's speed.

    python -m evals.stream_bench
"""

from __future__ import annotations

import json
import socket
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import structlog
import uvicorn
from langchain_core.messages import AIMessage, AIMessageChunk

from src.api import qa_routes
from src.api import routes as api_routes
from src.api.limiter import ConcurrencyGate
from src.api.main import app
from src.config.settings import get_settings
from src.observability import TracedLLM
from src.services import rag
from src.services.kv import set_kv
from src.services.medical_kg import MedicalKG, bundled_demo_path

RESULTS = Path(__file__).parent / "results"
PREFILL, PER_CHUNK, CHARS_PER_CHUNK = 0.30, 0.04, 4
TEXT = "资料列出咳嗽、发热与胸痛[E1]。" + "以上内容仅为资料摘录，需由医生判断[E1]。" * 4
REPLY = json.dumps({"answer": TEXT}, ensure_ascii=False)
CHUNKS = [REPLY[i:i + CHARS_PER_CHUNK] for i in range(0, len(REPLY), CHARS_PER_CHUNK)]


class SimulatedModel:
    """Sleeps like a remote model; counts how many chunks were really produced and how many streams closed."""

    def __init__(self):
        self.lock = threading.Lock()
        self.produced = self.opened = self.closed = 0

    def invoke(self, messages):
        time.sleep(PREFILL + PER_CHUNK * len(CHUNKS))
        return AIMessage(content=REPLY)

    def stream(self, messages):
        with self.lock:
            self.opened += 1
        try:
            time.sleep(PREFILL)
            for chunk in CHUNKS:
                time.sleep(PER_CHUNK)
                with self.lock:
                    self.produced += 1
                yield AIMessageChunk(content=chunk)
        finally:
            with self.lock:
                self.closed += 1

    def reset(self):
        with self.lock:
            self.produced = self.opened = self.closed = 0


class Server:
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 20
        while not self.server.started and time.time() < deadline:
            time.sleep(0.05)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def pct(values, q):
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * q))] * 1000) if ordered else 0


def stream_once(client, base, question, *, stop_after_deltas=None):
    """Return (first_delta_s, total_s, deltas, final_event) for one SSE request."""
    t0, first, deltas, final = time.perf_counter(), None, 0, None
    with client.stream("POST", f"{base}/api/v1/qa/rag/stream", json={"question": question}) as response:
        if response.status_code != 200:
            return None, time.perf_counter() - t0, 0, f"http_{response.status_code}"
        event = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event == "delta":
                deltas += 1
                first = first or time.perf_counter() - t0
                if stop_after_deltas and deltas >= stop_after_deltas:
                    return first, time.perf_counter() - t0, deltas, "client_left"   # leaving closes the socket
            elif line.startswith("data: ") and event in ("done", "error"):
                final = event
    return first, time.perf_counter() - t0, deltas, final


def block_once(client, base, question):
    t0 = time.perf_counter()
    response = client.post(f"{base}/api/v1/qa/rag", json={"question": question})
    return time.perf_counter() - t0, response.status_code


def run() -> dict:
    structlog.configure(processors=[lambda *a: (_ for _ in ()).throw(structlog.DropEvent())])
    model = SimulatedModel()
    report: dict = {"upstream": {"prefill_s": PREFILL, "per_chunk_s": PER_CHUNK, "chunks": len(CHUNKS),
                                 "full_generation_s": round(PREFILL + PER_CHUNK * len(CHUNKS), 2)}}
    with tempfile.TemporaryDirectory() as tmp:
        settings = get_settings().model_copy(update={
            "rag_backend": "demo", "rag_index_dir": tmp, "openai_api_key": "offline-bench", "redis_url": "",
            "qa_rate_limit_per_min": 10**7, "rag_cache_ttl_seconds": 1, "api_keys": "",
            "stream_heartbeat_seconds": 5.0})
        kg = MedicalKG.load(bundled_demo_path())
        rag.get_settings = lambda: settings
        qa_routes.get_settings = lambda: settings
        qa_routes.get_medical_kg = lambda: kg
        qa_routes.get_chat_model = lambda **kw: TracedLLM(model)
        rag.build_index(kg, settings)
        set_kv(None)
        qa_routes.reset_limiter()
        names = sorted(kg.diseases) or ["肺炎"]

        def unique_questions():
            n = 0
            while True:  # a distinct tail per request: this bench measures the model path, not the cache
                yield f"{names[n % len(names)]}有哪些症状（第{n}次）"
                n += 1

        pool = unique_questions()
        transport = httpx.Limits(max_connections=200)
        try:
            with Server() as base, httpx.Client(timeout=60, trust_env=False, limits=transport) as client:
                api_routes._gate = ConcurrencyGate(64, 5.0)
                stream_once(client, base, next(pool))                                # warm-up (index, imports)

                # 1) one client: when does text appear, and when is the request over?
                one_stream = [stream_once(client, base, next(pool)) for _ in range(5)]
                one_block = [block_once(client, base, next(pool)) for _ in range(5)]
                report["single_client"] = {
                    "stream_first_text_ms_p50": pct([f for f, *_ in one_stream], 0.5),
                    "stream_total_ms_p50": pct([t for _, t, *_ in one_stream], 0.5),
                    "blocking_first_text_ms_p50": pct([t for t, _ in one_block], 0.5),
                    "deltas_per_stream": one_stream[0][2], "all_done": all(x[3] == "done" for x in one_stream)}

                # 2) 32 concurrent clients, enough permits: gateway overhead under parallel streams
                for label, fn in (("stream", lambda q: stream_once(client, base, q)),
                                  ("blocking", lambda q: block_once(client, base, q))):
                    qs = [next(pool) for _ in range(32)]
                    with ThreadPoolExecutor(32) as ex:
                        rows = list(ex.map(fn, qs))
                    if label == "stream":
                        report["concurrent_32_stream"] = {
                            "first_text_ms_p50": pct([r[0] for r in rows], 0.5),
                            "first_text_ms_p95": pct([r[0] for r in rows], 0.95),
                            "total_ms_p95": pct([r[1] for r in rows], 0.95),
                            "completed": sum(r[3] == "done" for r in rows)}
                    else:
                        report["concurrent_32_blocking"] = {
                            "first_text_ms_p50": pct([r[0] for r in rows], 0.5),
                            "first_text_ms_p95": pct([r[0] for r in rows], 0.95),
                            "completed": sum(r[1] == 200 for r in rows)}

                # 3) overload: 4 permits, short queue; excess is refused BEFORE the stream opens
                api_routes._gate = ConcurrencyGate(4, 0.2)
                qs = [next(pool) for _ in range(16)]
                with ThreadPoolExecutor(16) as ex:
                    rows = list(ex.map(lambda q: stream_once(client, base, q), qs))
                report["overload_16_clients_4_permits"] = {
                    "done": sum(r[3] == "done" for r in rows), "refused_503_before_stream":
                        sum(r[3] == "http_503" for r in rows), "other": sum(r[3] not in ("done", "http_503") for r in rows)}

                # 4) clients leave after 2 deltas: is the permit released and is the upstream stopped?
                api_routes._gate = ConcurrencyGate(4, 0.2)
                model.reset()
                qs = [next(pool) for _ in range(4)]
                with ThreadPoolExecutor(4) as ex:
                    left = list(ex.map(lambda q: stream_once(client, base, q, stop_after_deltas=2), qs))
                t0 = time.perf_counter()
                recovered = None
                while time.perf_counter() - t0 < 5:
                    nxt = stream_once(client, base, next(pool), stop_after_deltas=1)
                    if nxt[3] == "client_left":
                        recovered = round(time.perf_counter() - t0, 2)
                        break
                    time.sleep(0.05)
                time.sleep(1.0)
                report["client_disconnect"] = {
                    "clients_left": sum(r[3] == "client_left" for r in left),
                    "permit_reusable_after_s": recovered,
                    "upstream_streams_opened": model.opened, "upstream_streams_closed": model.closed,
                    "chunks_produced": model.produced, "chunks_if_run_to_end": model.opened * len(CHUNKS)}
        finally:
            set_kv(None)
            qa_routes.reset_limiter()
            api_routes._gate = None
            structlog.reset_defaults()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "stream_bench.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "stream_bench.md").write_text(render(report), encoding="utf-8")
    return report


def render(r: dict) -> str:
    u, s = r["upstream"], r["single_client"]
    c1, c2, o, d = r["concurrent_32_stream"], r["concurrent_32_blocking"], r["overload_16_clients_4_permits"], r["client_disconnect"]
    return "\n".join([
        "# SSE 流式 vs 阻塞（真实 uvicorn + 模拟上游；非真实模型延迟）", "",
        f"上游模拟：首 token 前 {u['prefill_s']}s，其后每 {u['per_chunk_s']}s 一个 chunk，共 {u['chunks']} 个，完整生成约 {u['full_generation_s']}s。",
        "表中数值反映网关对给定模型速度的处理方式，不代表任何真实供应商速度。", "",
        "| 场景 | 指标 | 流式 | 阻塞 |", "|---|---|---:|---:|",
        f"| 单客户端 | 首段文字可见 p50 (ms) | {s['stream_first_text_ms_p50']} | {s['blocking_first_text_ms_p50']} |",
        f"| 单客户端 | 请求结束 p50 (ms) | {s['stream_total_ms_p50']} | {s['blocking_first_text_ms_p50']} |",
        f"| 32 并发 | 首段文字可见 p50 / p95 (ms) | {c1['first_text_ms_p50']} / {c1['first_text_ms_p95']} | {c2['first_text_ms_p50']} / {c2['first_text_ms_p95']} |",
        f"| 32 并发 | 完成数 | {c1['completed']} | {c2['completed']} |", "",
        f"过载（16 客户端 / 4 permits / 排队 0.2s）：完成 {o['done']}，流打开前即被 503 拒绝 {o['refused_503_before_stream']}，其他 {o['other']}。", "",
        f"客户端中途离开（4 路各读 2 段后断开）：离开 {d['clients_left']} 路；断开后新请求（排队上限 0.2s）成功取得 permit 并读到首段文字，累计用时 {d['permit_reusable_after_s']}s；"
        f"上游共打开 {d['upstream_streams_opened']} 路（含该新请求）/ 关闭 {d['upstream_streams_closed']} 路；"
        f"实际生成 {d['chunks_produced']} 个 chunk，若全部跑完应为 {d['chunks_if_run_to_end']}。", ""])


if __name__ == "__main__":
    print(render(run()))
