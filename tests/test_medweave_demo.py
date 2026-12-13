"""Public quick-start contract. No local dataset or model account required."""

import re
from pathlib import Path
from xml.etree import ElementTree

from fastapi.testclient import TestClient

from src.api.main import app
from src.services.medical_kg import MedicalKG, bundled_demo_path


def test_public_workbench():
    page = TestClient(app).get("/")
    assert page.status_code == 200
    assert "MedWeave" in page.text and "MedWeave" in app.title
    ids = re.findall(r'\bid="([\w-]+)"', page.text)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'\$\("([\w-]+)"\)', page.text)) <= set(ids)
    assert "/qa/retrieve" in page.text and "awaiting_review" in page.text
    assert "thread_id:" not in page.text
    assert "HIPAA 合规" not in page.text
    root = Path(__file__).resolve().parents[1]
    assert ElementTree.parse(root / "assets/medweave.svg").getroot().tag.endswith("svg")


def test_quickstart_uses_only_bundled_records(monkeypatch):
    kg = MedicalKG.load(bundled_demo_path())
    assert kg.disease_count == 6
    monkeypatch.setattr("src.api.qa_routes.get_medical_kg", lambda: kg)
    client = TestClient(app)
    for question in ("肺炎有哪些症状", "糖尿病要做什么检查", "高血压看什么科"):
        data = client.post("/api/v1/qa/knowledge", json={"question": question}).json()
        assert data["answerable"] and data["hits"][0]["evidence"][0]["line"] > 0
    refused = client.post("/api/v1/qa/knowledge", json={"question": "肺炎的停车费是多少"}).json()
    assert not refused["answerable"] and refused["refusal_reason"]
    ranked = client.post("/api/v1/qa/retrieve", json={"query": "发热、咳嗽、胸痛"}).json()
    first = ranked["candidates"][0]
    assert first["disease"] == "肺炎"
    assert first["bm25_rank"] and first["overlap_rank"]
    assert first["evidence"]["source"] == "kg_demo.jsonl"
