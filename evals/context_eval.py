"""Offline context-budget measurement on retrieved evidence. No model, no provider requests.

For each query the same top-4 evidence the direct RAG path sends is packed under several
budgets. Reported: estimated evidence tokens, items truncated or dropped, and whether the
gold disease (when known) is still present after packing. Token counts are estimates.
"""

import json
import statistics

from src.agents.context import ContextBudget, estimate_tokens
from src.services.medical_kg import get_medical_kg
from src.services.rag import retrieve

from .rag_templates import COLLOQUIAL

FIELD_QUERIES = [
    "糖尿病不能吃什么", "高血压吃什么药", "肺炎如何预防", "痛风怎么治疗", "失眠的症状有哪些",
    "胃溃疡的并发症有哪些", "尿路感染需要做什么检查", "荨麻疹挂什么科", "感冒怎么预防", "阑尾炎怎么治疗",
]


def pack(records, limit, item):
    budget = ContextBudget(limit, item)
    kept = budget.admit(records)
    return kept, budget.manifest()


def evaluate(kg, queries, budgets):
    rows = []
    for question, gold in queries:
        found = retrieve(kg, question, 4)["candidates"]
        records = [{"source": c["evidence"], "text": c["text"]} for c in found]
        rows.append((gold, records))
    report = {"queries": len(rows), "raw_tokens_mean": round(statistics.mean(
        sum(estimate_tokens(r["text"]) for r in records) for _, records in rows), 1)}
    for limit, item in budgets:
        tokens, truncated, dropped, retained, with_gold = [], 0, 0, 0, 0
        for gold, records in rows:
            kept, stats = pack(records, limit, item)
            tokens.append(stats["used"])
            truncated += stats["evidence_truncated"]
            dropped += stats["dropped_budget"] + stats["dropped_duplicate"]
            present = gold is not None and any(r["source"].get("disease") == gold for r in records)
            if present:
                with_gold += 1
                retained += any(r["source"].get("disease") == gold for r in kept)
        report[f"limit_{limit}_item_{item}"] = {
            "tokens_mean": round(statistics.mean(tokens), 1), "tokens_max": max(tokens),
            "items_truncated": truncated, "items_dropped": dropped,
            "gold_in_top4": with_gold, "gold_retained_after_packing": retained}
    return report


def main():
    kg = get_medical_kg()
    if kg.disease_count < 1000:
        raise SystemExit("请配置完整 MEDICAL_KG_JSON；六条示例不足以评测。")
    budgets = [(1800, 420), (400, 150), (200, 100)]
    colloquial = [(q, g) for q, g in COLLOQUIAL if g in kg.diseases]
    print(json.dumps({"index": kg.index_version, "diseases": kg.disease_count,
                      "colloquial_symptom_queries": evaluate(kg, colloquial, budgets),
                      "single_disease_field_queries": evaluate(kg, [(q, None) for q in FIELD_QUERIES], budgets)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
