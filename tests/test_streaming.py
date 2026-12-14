"""SSE answer streaming: incremental extraction, validation, back-pressure, cancellation, permits."""

import asyncio
import json
import random
import threading
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk

from src.api import qa_routes
from src.api.limiter import ConcurrencyGate
from src.api.main import app
from src.observability import TracedLLM, metrics
from src.services import streaming
from src.services.streaming import AnswerExtractor, stream_answer
from tests.test_backend_context import kb  # noqa: F401  (fixture reuse)


def collect(extractor: AnswerExtractor, text: str, sizes) -> str:
    out, i = [], 0
    for size in sizes:
        out.append(extractor.feed(text[i:i + size]))
        i += size
    out.append(extractor.feed(text[i:]))
    return "".join(out)


@pytest.mark.parametrize("payload", [
    {"answer": "资料列出咳嗽[E1]与发热[E2]。"},
    {"answer": 'He said "hi"\\ back\nnew line\ttab / slash'},
    {"answer": "中文\u4e2d\u6587 emoji \U0001F600 ✓"},
    {"answer": ""},
])
def test_extractor_matches_json_for_every_split(payload):
    text = json.dumps(payload, ensure_ascii=False) + " trailing"
    ascii_text = json.dumps(payload, ensure_ascii=True)            # \uXXXX escapes, surrogate pairs
    rng = random.Random(7)
    for raw in (text, ascii_text, "```json\n" + ascii_text + "\n```"):
        assert collect(AnswerExtractor(), raw, [1] * len(raw)) == payload["answer"]
        for _ in range(50):
            sizes = [rng.randint(1, 7) for _ in range(len(raw))]
            ex = AnswerExtractor()
            assert collect(ex, raw, sizes) == payload["answer"]


def test_extractor_never_emits_a_lone_surrogate():
    got = collect(AnswerExtractor(), '{"answer":"a\\ud83dz\\ude00"}', [2] * 14)
    got.encode("utf-8")                                              # would raise on a lone surrogate
    assert got == "a\ufffdz\ufffd"


def test_extractor_ignores_key_text_inside_other_values_and_stops_at_close():
    ex = AnswerExtractor()
    text = '{"note":"answer","answer":"真正的答案","extra":"answer"}'
    assert collect(ex, text, [3] * 30) == "真正的答案" and ex.done


def test_extractor_never_emits_for_non_string_answer():
    assert collect(AnswerExtractor(), '{"answer": null}', [2] * 10) == ""


class StreamModel:
    """Streams a fixed JSON reply in small chunks; records whether the upstream stream was closed."""

    def __init__(self, text, size=6, delay=0.0, fail_after=None, gate=None):
        self.text, self.size, self.delay, self.fail_after, self.gate = text, size, delay, fail_after, gate
        self.calls, self.closed, self.produced = [], threading.Event(), 0

    def stream(self, messages):
        self.calls.append(list(messages))
        try:
            for n, i in enumerate(range(0, len(self.text), self.size)):
                if self.fail_after is not None and n >= self.fail_after:
                    raise RuntimeError("upstream reset")
                if self.gate is not None:
                    self.gate.wait(5)
                if self.delay:
                    time.sleep(self.delay)
                self.produced += 1
                yield AIMessageChunk(content=self.text[i:i + self.size])
        finally:
            self.closed.set()

    def invoke(self, messages):  # must not be used by the stream route
        raise AssertionError("stream route called invoke")


def events(response) -> list[tuple[str, dict]]:
    out = []
    for frame in response.text.split("\n\n"):
        if not frame.strip() or frame.startswith(":"):
            continue
        name, data = frame.split("\n", 1)
        out.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def stream_post(client, **body):
    return client.post("/api/v1/qa/rag/stream", json=body)


ANSWER = '{"answer":"资料列出咳嗽[E1]。"}'


def install(monkeypatch, model):
    monkeypatch.setattr(qa_routes, "get_chat_model", lambda **kw: TracedLLM(model))


def test_stream_emits_meta_deltas_then_validated_done(kb, monkeypatch):
    model = StreamModel(ANSWER)
    install(monkeypatch, model)
    response = stream_post(TestClient(app), question="肺炎有哪些症状")
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"].startswith("no-cache") and response.headers["x-accel-buffering"] == "no"
    names = [n for n, _ in events(response)]
    assert names[0] == "meta" and names[-1] == "done" and names.count("delta") >= 3
    parsed = events(response)
    streamed = "".join(d["text"] for n, d in parsed if n == "delta")
    done = parsed[-1][1]
    assert streamed == "资料列出咳嗽[E1]。" == done["answer"]
    assert done["answerable"] and done["citations"][0]["id"] == "E1" and done["retract"] is False
    assert done["cache"] == "miss" and done["trace"]["llm"]["calls"] == 1
    assert [e["id"] for e in parsed[0][1]["evidence"]][0] == "E1"


def test_second_identical_stream_is_a_cache_hit_without_a_model_call(kb, monkeypatch):
    model = StreamModel(ANSWER)
    install(monkeypatch, model)
    client = TestClient(app)
    stream_post(client, question="肺炎有哪些症状")
    again = events(stream_post(client, question="肺炎有哪些症状"))
    assert [n for n, _ in again] == ["meta", "done"]
    assert again[-1][1]["cache"] == "hit" and again[-1][1]["answer"] == "资料列出咳嗽[E1]。"
    assert len(model.calls) == 1
    # The blocking route shares the same cache entry.
    blocking = client.post("/api/v1/qa/rag", json={"question": "肺炎有哪些症状"}).json()
    assert blocking["cache"] == "hit"


def test_invalid_citation_after_streaming_is_retracted_and_not_cached(kb, monkeypatch):
    model = StreamModel('{"answer":"没有依据的结论[E9]。"}')
    install(monkeypatch, model)
    client = TestClient(app)
    parsed = events(stream_post(client, question="肺炎有哪些症状"))
    done = parsed[-1][1]
    assert any(n == "delta" for n, _ in parsed)                       # text was already shown ...
    assert not done["answerable"] and done["refusal_reason"] == "invalid_citation" and done["retract"] is True
    assert done["citations"] == []
    stream_post(client, question="肺炎有哪些症状")
    assert len(model.calls) == 2                                     # refusals are never cached


def test_upstream_failure_mid_stream_is_an_error_event_and_frees_the_permit(kb, monkeypatch):
    model = StreamModel(ANSWER, fail_after=2)
    install(monkeypatch, model)
    gate = ConcurrencyGate(1, 0.2)
    monkeypatch.setattr(qa_routes, "get_gate", lambda: gate)
    parsed = events(stream_post(TestClient(app), question="肺炎有哪些症状"))
    assert parsed[-1][0] == "error" and parsed[-1][1]["reason"] == "generation_failed"
    assert "done" not in [n for n, _ in parsed]
    assert model.closed.wait(2)
    with gate.slot():                                                # permit is back
        pass


def test_busy_gate_rejects_before_the_stream_opens(kb, monkeypatch):
    install(monkeypatch, StreamModel(ANSWER))
    gate = ConcurrencyGate(1, 0.05)
    monkeypatch.setattr(qa_routes, "get_gate", lambda: gate)
    with gate.slot():
        response = stream_post(TestClient(app), question="肺炎有哪些症状")
    assert response.status_code == 503 and "Retry-After" in response.headers


def test_follow_up_stream_uses_history_and_skips_cache(kb, monkeypatch):
    model = StreamModel(ANSWER)
    install(monkeypatch, model)
    client = TestClient(app)
    sid = "session-stream-1"
    stream_post(client, question="肺炎有哪些症状", session_id=sid)
    second = events(stream_post(client, question="它挂什么科", session_id=sid))[-1][1]
    assert second["cache"] == "bypass" and second["session"] == {"turns_used": 1, "resolved_question": "肺炎挂什么科"}
    assert len(model.calls) == 2 and model.calls[1][2].content.startswith("<<<HISTORY_DATA")


def test_no_evidence_answers_without_model_or_permit(kb, monkeypatch):
    model = StreamModel(ANSWER)
    install(monkeypatch, model)
    gate = ConcurrencyGate(1, 0.05)
    monkeypatch.setattr(qa_routes, "get_gate", lambda: gate)
    monkeypatch.setattr(qa_routes, "prepare_direct", lambda *a, **k: (None, {}, {
        "answerable": False, "answer": "x", "refusal_reason": "no_evidence", "citations": [], "tools": []}))
    with gate.slot():                                                # even a full gate does not matter
        parsed = events(stream_post(TestClient(app), question="肺炎有哪些症状"))
    assert [n for n, _ in parsed] == ["meta", "done"] and parsed[-1][1]["refusal_reason"] == "no_evidence"
    assert not model.calls


# ----------------------- core generator: cancellation, timeout, back-pressure ----------------------- #

def run(coro):
    return asyncio.run(coro)


def make_stream(model, **kw):
    params = dict(finalize=lambda text: {"answerable": True, "answer": text, "citations": [], "refusal_reason": None},
                  describe_error=lambda exc: {"reason": "x", "retryable": False}, meta={}, max_seconds=5,
                  heartbeat=1, queue_chunks=8)
    params.update(kw)
    return stream_answer(model, ["m"], **params)


def test_closing_the_stream_stops_the_model_thread_and_the_active_gauge():
    model = StreamModel('{"answer":"' + "字" * 400 + '"}', size=4, delay=0.01)
    before = metrics.counter_value("rag_stream_total", outcome="cancelled")

    async def scenario():
        agen = make_stream(model)
        seen = 0
        async for frame in agen:
            if frame.startswith("event: delta"):
                seen += 1
                if seen == 3:
                    break
        await agen.aclose()                                          # what SSEResponse does on disconnect

    run(scenario())
    assert model.closed.wait(2), "upstream stream must be closed after the client left"
    assert model.produced < 100                                      # generation stopped early (400 chars / 4 = 100+ chunks)
    assert metrics.counter_value("rag_stream_total", outcome="cancelled") == before + 1
    assert streaming._ACTIVE == 0


def test_idle_stream_sends_heartbeats_then_times_out():
    gate = threading.Event()
    model = StreamModel(ANSWER, gate=gate)

    async def scenario():
        return [f async for f in make_stream(model, heartbeat=0.05, max_seconds=0.3)]

    frames = run(scenario())
    gate.set()
    assert any(f.startswith(": ping") for f in frames)
    assert frames[-1].startswith("event: error") and "stream_timeout" in frames[-1]
    assert model.closed.wait(2)


def test_slow_consumer_back_pressures_the_model_thread():
    model = StreamModel('{"answer":"' + "字" * 600 + '"}', size=2)

    async def scenario():
        agen = make_stream(model, queue_chunks=2)
        got = 0
        async for frame in agen:
            if frame.startswith("event: delta"):
                got += 1
                if got == 3:
                    await asyncio.sleep(0.4)                         # client stalls
                    produced = model.produced
                    await agen.aclose()
                    return produced

    produced = run(scenario())
    assert produced < 20, f"model produced {produced} chunks while the client stalled; queue is not bounded"
    assert model.closed.wait(2)
