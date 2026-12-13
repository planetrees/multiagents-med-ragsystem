"""Offline tests for the merged knowledge-graph Q&A and image router."""

import base64
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app
from src.services.image_router import build_samples, classify_png
from src.services.medical_kg import MedicalKG

FIXTURE = Path(__file__).parent / "fixtures" / "kg_mini.jsonl"


def _kg() -> MedicalKG:
    return MedicalKG.load(FIXTURE)


def test_symptom_intent_beats_shorter_overlap():
    result = _kg().answer("肺炎的治疗周期是多久")
    assert result["entity"]["name"] == "肺炎"
    assert result["kg_mode"] == "offline_json"
    assert result["neo4j_connected"] is False
    relations = [hit["relation"] for hit in result["hits"]]
    assert relations == ["治疗周期"]
    assert result["hits"][0]["value"] == "1-2周"


def test_disease_symptoms_and_forbidden_food():
    kg = _kg()
    symptoms = kg.answer("肺炎有哪些症状")
    assert "发热" in symptoms["hits"][0]["values"]
    food = kg.answer("糖尿病不能吃什么")
    assert food["entity"]["name"] == "糖尿病"
    assert "含糖饮料" in food["hits"][0]["values"]


def test_long_symptom_phrase_matches_a_short_fragment():
    from src.services.medical_kg import record_from_obj
    kg = MedicalKG([
        record_from_obj({"name": "肺炎", "symptom": ["咳嗽伴发热"], "desc": "肺部感染"}),
    ], source="memory")
    result = kg.answer("发热可能见于哪些病")
    assert result["entity"]["name"] == "发热"
    assert "肺炎" in result["hits"][0]["values"]
    assert "不是诊断" in result["answer"]


def test_symptom_reverse_is_not_a_diagnosis():
    result = _kg().answer("发热可能见于哪些病")
    assert result["entity"] == {"type": "症状", "name": "发热"}
    assert "肺炎" in result["hits"][0]["values"]
    assert "不是诊断" in result["answer"]


def test_drug_producer_lookup():
    result = _kg().answer("阿莫西林的生产商是哪家")
    assert result["entity"]["name"] == "阿莫西林"
    assert "示例制药" in result["hits"][0]["values"]


def test_department_question():
    result = _kg().answer("高血压看什么科")
    assert result["entity"]["name"] == "高血压"
    assert "心血管内科" in result["hits"][0]["values"]


def test_image_samples_route_and_low_confidence_handoff():
    samples = build_samples()
    chest = classify_png(samples["chest_xray"])
    brain = classify_png(samples["brain_mri"])
    skin = classify_png(samples["skin_lesion"])
    ambiguous = classify_png(samples["ambiguous"])
    assert chest["modality"] == "CHEST_XRAY" and chest["diagnostic"] is False
    assert brain["modality"] == "BRAIN_MRI"
    assert skin["modality"] == "SKIN_LESION"
    assert ambiguous["modality"] == "OTHER"
    assert ambiguous["handoff"] == "knowledge_graph"
    assert chest["vision_weights"] == "not_bundled"
    assert chest["brain_tumor_model"] == "upstream_tbd"


def test_qa_http_knowledge_and_image(monkeypatch):
    kg = _kg()
    monkeypatch.setattr("src.api.qa_routes.get_medical_kg", lambda: kg)
    client = TestClient(app)

    knowledge = client.post("/api/v1/qa/knowledge", json={"question": "肺炎有哪些症状"})
    assert knowledge.status_code == 200
    body = knowledge.json()
    assert body["entity"]["name"] == "肺炎"
    assert "发热" in body["hits"][0]["values"]

    image = client.post(
        "/api/v1/qa/image",
        json={
            "filename": "chest.png",
            "question": "肺炎有哪些症状",
            "image_base64": base64.b64encode(build_samples()["chest_xray"]).decode(),
        },
    )
    assert image.status_code == 200, image.text
    payload = image.json()
    assert payload["image"]["modality"] == "CHEST_XRAY"
    assert payload["knowledge"]["entity"]["name"] == "肺炎"

    missing = client.post("/api/v1/qa/image/sample", json={"sample_id": "nope"})
    assert missing.status_code == 404
