"""Compare retrieval only, on the same hand-written queries. No LLM requests."""

import json
from time import perf_counter

from src.services.hybrid_retriever import SYMPTOM_SYNONYMS, normalise_query
from src.services.medical_kg import get_medical_kg
from src.services.rag import retrieve

from .rag_eval import _rank_metrics
from .rag_templates import COLLOQUIAL


def compare(kg, cases):
    baseline, before_rerank, reranked = [], [], []
    start = perf_counter()
    for question, gold in cases:
        text = normalise_query(question, SYMPTOM_SYNONYMS)
        old = kg.retriever.search(text, kg.symptom_terms(text), top_k=8)
        # Keep the entire reranking pool so both arms use exactly the same
        # eligibility filters. _rank_metrics only evaluates the first 8.
        new = retrieve(kg, question, top_k=16)
        if new["reranker"] is None:
            raise ValueError("请启用 RAG_RERANK_ENABLED=true 后再比较重排前后的排名")
        original = sorted(new["candidates"], key=lambda c: c["rrf_rank"])
        baseline.append(([item.disease for item in old["candidates"]], gold))
        before_rerank.append(([item["disease"] for item in original], gold))
        reranked.append(([item["disease"] for item in new["candidates"]], gold))
    if not reranked:
        raise ValueError("No in-library labels")
    return {
        "version": kg.index_version, "diseases": kg.disease_count,
        "embedding": new["embedding"], "reranker": new["reranker"],
        "rrf": _rank_metrics(baseline), "before_rerank": _rank_metrics(before_rerank),
        "hybrid": _rank_metrics(reranked),
        "total_seconds_including_startup": round(perf_counter() - start, 2),
    }


if __name__ == "__main__":
    kg = get_medical_kg()
    if kg.disease_count < 1000:
        raise SystemExit("请配置完整 MEDICAL_KG_JSON。六条示例仅用于接口测试。")
    included = [(q, gold) for q, gold in COLLOQUIAL if gold in kg.diseases]
    print(json.dumps(compare(kg, included), indent=2))
