"""Real sqlite-vec and LangChain tool serialization, no external model or patient data."""

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from src.agents.evidence_agent import answer_question
from src.api import qa_routes
from src.api.main import app
from src.config.settings import get_settings
from src.observability import TracedLLM
from src.services import rag
from src.services.medical_kg import MedicalKG, bundled_demo_path


@pytest.fixture
def kb(tmp_path, monkeypatch):
    settings = get_settings().model_copy(update={
        "rag_backend": "demo", "rag_index_dir": str(tmp_path), "openai_api_key": "offline-test",
        "rag_rerank_enabled": True,
    })
    kg = MedicalKG.load(bundled_demo_path())
    monkeypatch.setattr(rag, "get_settings", lambda: settings)
    monkeypatch.setattr(qa_routes, "get_settings", lambda: settings)
    monkeypatch.setattr(qa_routes, "get_medical_kg", lambda: kg)
    rag.build_index(kg, settings)
    return kg


def test_three_channels_and_stale_index(kb):
    client = TestClient(app)
    payload = {"query": "发热、咳嗽、胸痛", "mode": "hybrid", "top_k": 2}
    res = client.post("/api/v1/qa/retrieve", json=payload).json()
    assert res["embedding"].startswith("hash-")
    top = res["candidates"][0]
    assert top["disease"] == "肺炎" and top["evidence"]["line"] == 1
    assert set(top["ranks"]) == {"bm25", "symptom", "vector"}
    assert top["rerank_score"] == 1
    kb.index_version = "changed"
    assert client.post("/api/v1/qa/retrieve", json=payload).status_code == 503
    assert client.post("/api/v1/qa/retrieve", json={**payload, "mode": "rrf"}).status_code == 200


def test_failed_rebuild_does_not_publish_partial_index(kb, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(rag.DemoModels, "encode", lambda *args: iter([[1.0], [float("nan")]]))
        with pytest.raises(ValueError):
            rag.build_index(kb, rag.get_settings())
    assert rag.retrieve(kb, "肺炎有哪些症状")["candidates"][0]["disease"] == "肺炎"


def test_semantic_only_candidate_and_cross_encoder_order(kb, monkeypatch):
    # Exercise a learned-model interface without downloading weights in CI.
    class Models:
        embedding_name = "test-bi"
        reranker_name = "test-cross"

        def encode(self, texts, *, query=False):
            for text in texts:
                yield [1, 0] if query or "肺炎" in text else [0.9, 0.1]

        def rerank(self, query, docs):
            return [1 if "偏头痛" in doc else 0 for doc in docs]

    config = rag.get_settings().model_copy(update={"rag_backend": "fastembed"})
    monkeypatch.setattr(rag, "get_models", lambda _: Models())
    rag.build_index(kb, config)
    result = rag.retrieve(kb, "unseen", settings=config)
    assert result["candidates"][0]["disease"] == "偏头痛"
    assert set(result["candidates"][0]["ranks"]) == {"vector"}


class Script:
    def __init__(self, *messages):
        self.messages = iter(messages)
        self.calls = []

    def bind_tools(self, tools):
        assert len(tools) == 3
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return next(self.messages)


def tool(name="SearchEvidence", args=None, cid="one"):
    return {"id": cid, "name": name, "args": args if args is not None else {"query": "肺炎有哪些症状"}}


def test_direct_retrieval_citations_and_refusal(kb):
    fake = Script(AIMessage(content='{"answer":"资料列出咳嗽[E1]。"}'))
    out = answer_question(kb, "肺炎有哪些症状", fake)
    assert out["answerable"] and out["citations"][0]["source"]["line"] == 1
    assert "咳嗽" in fake.calls[0][-1].content
    for query in ("肺炎的停车费是多少", "zzzzunknown"):
        assert answer_question(kb, query, fake)["refusal_reason"] == "no_evidence"
    assert len(fake.calls) == 1


@pytest.mark.parametrize("raw", ['{"answer":"编造[E9]"}', '{"answer":"无引用"}',
                                  '{"answer":"混合[E1][E99]"}', 'invalid'])
def test_unverified_answer_never_returned(kb, raw):
    result = answer_question(kb, "肺炎有哪些症状", Script(AIMessage(content=raw)))
    assert not result["answerable"] and not result["citations"]


@pytest.mark.parametrize("calls,reason", [
    ([tool("Unknown")], "invalid_tool_call"),
    ([tool(args={"query": "肺炎", "extra": 1})], "invalid_tool_arguments"),
    ([tool("CheckInteractions", {"drugs": ["aspirin"]})], "invalid_tool_arguments"),
    ([tool(), tool(cid="two")], "repeated_tool_call"),
    ([tool(), tool("LookupICD10", {"code": "J18.9"})], "invalid_tool_call"),
    ([tool()] * 5, "tool_budget"),
    ([], "no_evidence"),
])
def test_invalid_actions_stop(kb, calls, reason):
    fake = Script(AIMessage(content="", tool_calls=calls))
    assert answer_question(kb, "资料", fake, agentic=True)["refusal_reason"] == reason
    assert len(fake.calls) == 1


def test_openai_wire_protocol_and_trace(kb, monkeypatch):
    sent = []

    def provider(req):
        sent.append(json.loads(req.content))
        msg = {"role": "assistant", "content": None}
        if len(sent) < 3:
            selected = ([tool(), tool("LookupICD10", {"code": "J18.9"}, "two")] if len(sent) == 1 else
                        [tool("CheckInteractions", {"drugs": ["warfarin", "aspirin"]}, "three")])
            msg["tool_calls"] = [
                {"id": t["id"], "type": "function",
                 "function": {"name": t["name"], "arguments": json.dumps(t["args"])}}
                for t in selected]
        else:
            msg["content"] = '{"answer":"症状见[E1]，编码见[E2]，有相互作用记录[E3]。"}'
        return httpx.Response(200, json={
            "id": "completion", "model": "offline-test", "object": "chat.completion", "created": 1,
            "choices": [{"message": msg, "index": 0,
                         "finish_reason": "tool_calls" if "tool_calls" in msg else "stop"}],
        })

    with httpx.Client(transport=httpx.MockTransport(provider)) as client:
        llm = ChatOpenAI(model="offline-test", api_key="offline-test", base_url="https://mock.invalid/v1",
                         http_client=client, max_retries=0)
        monkeypatch.setattr(qa_routes, "get_chat_model", lambda **kw: TracedLLM(llm))
        res = TestClient(app).post("/api/v1/qa/rag", json={"question": "查询示例", "mode": "agent"})
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["answerable"] and len(out["citations"]) == 3
    assert out["trace"]["llm"]["calls"] == 3
    assert len(sent[0]["tools"]) == 3 and "tools" not in sent[2]
    replies = [m for m in sent[2]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["one", "two", "three"]
    assert "DDI_DATABASE" in replies[-1]["content"]


def test_provider_errors_redacted(kb, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("sensitive provider payload")

    monkeypatch.setattr(qa_routes, "get_chat_model", lambda **kw: SimpleNamespace(invoke=fail))
    res = TestClient(app).post("/api/v1/qa/rag", json={"question": "肺炎有哪些症状"})
    assert res.status_code == 502 and "sensitive" not in res.text


def test_direct_http_and_missing_provider(kb, monkeypatch):
    client = TestClient(app)
    req = {"question": "肺炎有哪些症状"}
    model = Script(AIMessage(content='{"answer":"可见发热[E1]。"}'))
    monkeypatch.setattr(qa_routes, "get_chat_model", lambda **kw: TracedLLM(model))
    response = client.post("/api/v1/qa/rag", json=req)
    assert response.status_code == 200
    data = response.json()
    assert data["citations"][0]["index_version"] == kb.index_version
    assert data["trace"]["llm"]["calls"] == 1
    assert data["trace"]["spans"][0]["node"] == "evidence_qa"
    assert req["question"] not in str(data["trace"])
    monkeypatch.setattr(qa_routes.get_settings(), "openai_api_key", "")
    assert client.post("/api/v1/qa/rag", json=req).status_code == 503
    assert len(model.calls) == 1


def test_tool_miss_cannot_be_treated_as_safety_confirmation(kb):
    fake = Script(
        AIMessage(content="", tool_calls=[tool("CheckInteractions", {"drugs": ["demo-a", "demo-b"]})]),
        AIMessage(content='{"answer":"安全[E1]"}'),
    )
    result = answer_question(kb, "查询", fake, agentic=True)
    assert result["refusal_reason"] == "no_evidence" and not result["citations"]
    assert result["tools"] == [{"name": "CheckInteractions", "hits": 0}]


def test_retrieval_comparison_reuses_the_same_queries(kb):
    from evals.evidence_eval import compare

    report = compare(kb, [("发热、咳嗽、胸痛", "肺炎"), ("头痛、恶心、畏光", "偏头痛")])
    assert report["rrf"]["n"] == report["before_rerank"]["n"] == report["hybrid"]["n"] == 2
    assert report["hybrid"]["hit@1"] == 1


def test_field_evidence_uses_requested_value_not_generic_summary(kb):
    assert not rag.retrieve(kb, "肺炎如何预防")["candidates"]
    kb.diseases["肺炎"].prevent = "预防字段测试内容"
    assert "预防字段测试内容" not in rag.document(kb.diseases["肺炎"])
    fake = Script(AIMessage(content='{"answer":"预防字段测试内容[E1]。"}'))
    result = answer_question(kb, "肺炎如何预防", fake)
    assert "预防字段测试内容" in fake.calls[0][-1].content
    assert result["citations"][0]["source"]["field"] == "预防措施"


def test_rerank_switch_reuses_index_and_keeps_rrf_order(kb, monkeypatch):
    from evals.evidence_eval import compare

    query = "发热、咳嗽、胸痛"
    prior = sorted(rag.retrieve(kb, query, 16)["candidates"], key=lambda c: c["rrf_rank"])
    monkeypatch.setattr(rag.get_settings(), "rag_rerank_enabled", False)
    monkeypatch.setattr(rag.DemoModels, "rerank", lambda *args: pytest.fail("unexpected rerank"))
    result = rag.retrieve(kb, query, 16)
    assert result["reranker"] is None
    assert [c["disease"] for c in result["candidates"]] == [c["disease"] for c in prior]
    assert all(c["rerank_score"] is None for c in result["candidates"])
    with pytest.raises(ValueError, match="RAG_RERANK_ENABLED"):
        compare(kb, [(query, "肺炎")])
