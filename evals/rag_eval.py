"""Offline retrieval/QA evaluation for the medical knowledge graph.

Run:  python -m evals.rag_eval
Needs the real KG (RAGQnASystem-main/data/medical.json or MEDICAL_KG_JSON).

What this measures, and what it does not
----------------------------------------
* Questions are built from the SAME knowledge base the system answers from. A score therefore says
  "the router/retriever is consistent with its own library", not "accurate in the real world".
* DEV templates were looked at while diagnosing the legacy router, so aliases were tuned on them.
  HELDOUT templates were frozen early but later used to diagnose a routing bug.
* The colloquial set is hand-written and tiny; the no-answer set is hand-written. Neither is
  clinician-reviewed. Treat them as regression sets, not as accuracy claims.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from src.services.hybrid_retriever import SYMPTOM_SYNONYMS
from src.services.medical_kg import _STOP_TERMS, Features, MedicalKG, resolve_kg_path

from .rag_templates import COLLOQUIAL, DEV, HELDOUT, NO_ANSWER

RESULTS = Path(__file__).parent / "results"
SEED = 20260713
N_DISEASES = 3000

ARMS: dict[str, Features] = {
    "legacy": Features.legacy(),
    "+aliases": Features(True, False, False, False, False, False),
    "+guard": Features(True, True, True, True, False, False),
    "full": Features(),
}


def build_arms(base: MedicalKG) -> dict[str, MedicalKG]:
    records = list(base.diseases.values())
    return {
        name: MedicalKG(records, source=base.source, features=feat, index_version=base.index_version)
        for name, feat in ARMS.items()
    }


def _gold_nonempty(rec, relation: str) -> bool:
    return bool(rec.attribute(relation)) if relation in (
        "疾病简介", "疾病病因", "预防措施", "治疗周期", "治愈概率", "疾病易感人群"
    ) else bool(rec.relation(relation))


def _classify(result: dict, disease: str, relation: str) -> str:
    entity = result.get("entity") or {}
    if entity.get("name") != disease or entity.get("type") != "疾病":
        return "wrong_entity" if entity else "refused"
    if not result.get("answerable") and result.get("refusal_reason") == "intent_not_understood":
        return "refused"
    for hit in result.get("hits", []):
        if hit["relation"] == relation and hit["found"]:
            return "correct"
    return "wrong_field"


def field_qa(kgs: dict[str, MedicalKG], templates: dict[str, list[str]]) -> dict:
    rng = random.Random(SEED)
    names = sorted(next(iter(kgs.values())).diseases)
    sample = rng.sample(names, min(N_DISEASES, len(names)))
    out: dict = {}
    for arm, kg in kgs.items():
        total = Counter()
        per_template: dict[str, dict] = {}
        for relation, tpls in templates.items():
            gold = [d for d in sample if _gold_nonempty(kg.diseases[d], relation)]
            for tpl in tpls:
                c = Counter(_classify(kg.answer(tpl.format(d=d)), d, relation) for d in gold)
                per_template[tpl] = {"relation": relation, "n": len(gold), **{k: c.get(k, 0) for k in
                                     ("correct", "wrong_field", "wrong_entity", "refused")}}
                total.update(c)
                total["n"] += len(gold)
        n = total["n"]
        out[arm] = {
            "n": n,
            **{k: round(total.get(k, 0) / n, 4) for k in ("correct", "wrong_field", "wrong_entity", "refused")},
            "silent_error": round((total["wrong_field"] + total["wrong_entity"]) / n, 4),
            "templates": per_template,
        }
    return out


def no_answer(kgs: dict[str, MedicalKG]) -> dict:
    out = {}
    for arm, kg in kgs.items():
        accepted = []
        for q in NO_ANSWER:
            r = kg.answer(q)
            if r.get("entity") and r.get("answerable"):
                accepted.append({"q": q, "entity": r["entity"]})
        out[arm] = {"n": len(NO_ANSWER), "false_accept": len(accepted),
                    "false_accept_rate": round(len(accepted) / len(NO_ANSWER), 4), "accepted": accepted}
    return out


def _synthetic_reverse(kg: MedicalKG, k: int, n: int, rng: random.Random) -> list[tuple[str, str, list[str]]]:
    pool = []
    for rec in kg.diseases.values():
        syms = [s for s in dict.fromkeys(rec.symptoms)
                if 2 <= len(s) <= 8 and s not in _STOP_TERMS and not any(ch in s for ch in "，、 ")]
        if len(syms) >= max(k, 3):
            pool.append((rec.name, syms))
    pool.sort()
    rows = []
    for name, syms in rng.sample(pool, min(n, len(pool))):
        picked = rng.sample(syms, k)
        rows.append((f"{'，'.join(picked)}可能是什么病", name, picked))
    return rows


def _rank_metrics(ranked_lists: list[tuple[list[str], str]]) -> dict:
    n = len(ranked_lists)
    hit = {1: 0, 5: 0, 8: 0}
    mrr = 0.0
    for ranked, gold in ranked_lists:
        if gold in ranked[:8]:
            pos = ranked.index(gold) + 1
            mrr += 1.0 / pos
            for k in hit:
                if pos <= k:
                    hit[k] += 1
    return {"n": n, "hit@1": round(hit[1] / n, 4), "hit@5": round(hit[5] / n, 4),
            "hit@8": round(hit[8] / n, 4), "mrr@8": round(mrr / n, 4)}


def reverse_lookup(kgs: dict[str, MedicalKG]) -> dict:
    full = kgs["full"]
    legacy = kgs["legacy"]
    retr = full.retriever
    out: dict = {}
    for k in (1, 2, 3):
        rng = random.Random(SEED + k)
        rows = _synthetic_reverse(full, k, 600, rng)
        arms: dict[str, list[tuple[list[str], str]]] = {m: [] for m in ("legacy", "bm25", "overlap", "rrf", "full_answer")}
        consistent = {"overlap": 0, "rrf": 0}
        for question, gold, picked in rows:
            r = legacy.answer(question)
            if r["hits"] and r["hits"][0]["relation"].startswith("症状"):
                arms["legacy"].append((list(r["hits"][0]["values"]), gold))
            elif r["entity"] and r["entity"]["type"] == "疾病":
                arms["legacy"].append(([r["entity"]["name"]], gold))
            else:
                arms["legacy"].append(([], gold))
            terms = full.symptom_terms(question)
            for mode in ("bm25", "overlap", "rrf"):
                cands = retr.search(question, terms, top_k=8, mode=mode)["candidates"]
                arms[mode].append(([c.disease for c in cands], gold))
                if mode in consistent and cands:
                    have = set(full.diseases[cands[0].disease].symptoms)
                    consistent[mode] += all(s in have for s in picked)
            f = full.answer(question)
            vals = f["hits"][0]["values"] if f["hits"] and f["hits"][0]["relation"].startswith("症状") else []
            arms["full_answer"].append((list(vals), gold))
        out[f"k={k}"] = {m: _rank_metrics(v) for m, v in arms.items()}
        out[f"k={k}"]["top1_contains_all_queried_symptoms"] = {
            m: round(c / len(rows), 4) for m, c in consistent.items()}
    return out


def colloquial(kgs: dict[str, MedicalKG]) -> dict:
    full = kgs["full"]
    no_syn = MedicalKG(list(full.diseases.values()), source=full.source,
                       features=Features(synonyms=False), index_version=full.index_version)
    present = [(q, g) for q, g in COLLOQUIAL if g in full.diseases]
    missing = [g for _, g in COLLOQUIAL if g not in full.diseases]
    arms = {"legacy": kgs["legacy"], "hybrid_without_synonyms": no_syn, "full": full}
    out: dict = {"n": len(present), "gold_not_in_kb": missing}
    for name, kg in arms.items():
        ranked = []
        for q, gold in present:
            r = kg.answer(q)
            vals = r["hits"][0]["values"] if r["hits"] and r["hits"][0]["relation"].startswith("症状") else []
            ranked.append((list(vals), gold))
        out[name] = _rank_metrics(ranked)
    return out


def latency(kgs: dict[str, MedicalKG]) -> dict:
    rng = random.Random(SEED)
    names = sorted(kgs["full"].diseases)
    pool = []
    for d in rng.sample(names, 300):
        pool += [f"{d}有哪些症状", f"{d}挂什么科", f"{d}要治多久"]
    pool += [r[0] for r in _synthetic_reverse(kgs["full"], 2, 150, rng)]
    pool += NO_ANSWER
    out = {}
    for arm in ("legacy", "full"):
        times = []
        for q in pool:
            t = time.perf_counter()
            kgs[arm].answer(q)
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        out[arm] = {"n": len(times), "p50_ms": round(times[len(times) // 2], 3),
                    "p95_ms": round(times[int(len(times) * 0.95)], 3), "mean_ms": round(statistics.fmean(times), 3)}
    return out


def run() -> dict:
    path = resolve_kg_path()
    t = time.perf_counter()
    base = MedicalKG.load(path)
    if base.disease_count < 1000:
        raise SystemExit("检索基准需要完整知识库。请设置 MEDICAL_KG_JSON；演示库请运行 pytest。")
    load_s = time.perf_counter() - t
    kgs = build_arms(base)
    report = {
        "kg": {"path": path.name, "diseases": base.disease_count, "symptom_vocab": len(base.symptom_index),
               "index_version": base.index_version, "load_seconds": round(load_s, 2),
               "hybrid_build_seconds": round(kgs["full"].hybrid_build_seconds, 2), "sample_diseases": min(N_DISEASES, base.disease_count)},
        "field_qa_dev": field_qa(kgs, DEV),
        "field_qa_heldout": field_qa(kgs, HELDOUT),
        "no_answer": no_answer(kgs),
        "reverse_lookup": reverse_lookup(kgs),
        "colloquial": colloquial(kgs),
        "latency": latency(kgs),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "rag_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "rag_eval.md").write_text(render_md(report), encoding="utf-8")
    return report


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_md(r: dict) -> str:
    L = ["# RAG / 知识图谱检索评测（离线、同源合成，见文末局限）", ""]
    k = r["kg"]
    L += [f"- 知识库：{k['diseases']} 种疾病 / {k['symptom_vocab']} 个症状词；index_version `{k['index_version']}`",
          f"- 冷启动加载 {k['load_seconds']}s，其中混合检索索引构建 {k['hybrid_build_seconds']}s；"
          f"字段问答每个变体抽样 {k['sample_diseases']} 个疾病", ""]
    for key, title in (("field_qa_dev", "字段问答 · DEV 问法（别名即据此调的，仅作参考）"),
                       ("field_qa_heldout", "字段问答 · HELDOUT 问法（回归集，非独立外部验证）")):
        L += [f"## {title}", "", "| 方案 | N | 答对 | 答非所问 | 实体错 | 拒答 | 静默错误率 |", "|---|---|---|---|---|---|---|"]
        for arm, v in r[key].items():
            L.append(f"| {arm} | {v['n']} | {_pct(v['correct'])} | {_pct(v['wrong_field'])} | "
                     f"{_pct(v['wrong_entity'])} | {_pct(v['refused'])} | {_pct(v['silent_error'])} |")
        L.append("")
    L += ["## 无答案 / 越界问句（应拒答）", "", "| 方案 | N | 误接收 | 误接收率 |", "|---|---|---|---|"]
    for arm, v in r["no_answer"].items():
        L.append(f"| {arm} | {v['n']} | {v['false_accept']} | {_pct(v['false_accept_rate'])} |")
    L += ["", "full 仍误接收的问句：" + ("、".join(x["q"] for x in r["no_answer"]["full"]["accepted"]) or "无"), ""]
    L += ["## 症状 → 疾病反查（合成多症状查询，金标 = 来源疾病）", ""]
    for kk, v in r["reverse_lookup"].items():
        L += [f"### {kk}", "", "| 方案 | N | Hit@1 | Hit@5 | Hit@8 | MRR@8 |", "|---|---|---|---|---|---|"]
        for m in ("legacy", "bm25", "overlap", "rrf", "full_answer"):
            x = v[m]
            L.append(f"| {m} | {x['n']} | {_pct(x['hit@1'])} | {_pct(x['hit@5'])} | {_pct(x['hit@8'])} | {x['mrr@8']} |")
        L += ["", "Top-1 包含全部查询症状（一致性）：" + "，".join(
            f"{m} {_pct(c)}" for m, c in v["top1_contains_all_queried_symptoms"].items()), ""]
    c = r["colloquial"]
    L += [f"## 口语多症状（手写，N={c['n']}，金标不在库内被剔除：{c['gold_not_in_kb'] or '无'}）", "",
          "| 方案 | Hit@1 | Hit@5 | Hit@8 | MRR@8 |", "|---|---|---|---|---|"]
    for m in ("legacy", "hybrid_without_synonyms", "full"):
        x = c[m]
        L.append(f"| {m} | {_pct(x['hit@1'])} | {_pct(x['hit@5'])} | {_pct(x['hit@8'])} | {x['mrr@8']} |")
    L += ["", "## 单次 answer() 延迟（进程内，ms）", "", "| 方案 | N | P50 | P95 | 均值 |", "|---|---|---|---|---|"]
    for arm, v in r["latency"].items():
        L.append(f"| {arm} | {v['n']} | {v['p50_ms']} | {v['p95_ms']} | {v['mean_ms']} |")
    L += ["", "## 评测边界", "",
          "- 题目由同一知识库合成：衡量「库内自洽」，不是真实用户准确率；",
          "- DEV 用于调整别名，HELDOUT 曾用于定位路由问题，不作为独立外部验证；",
          "- 口语集与无答案集为手写小样本，未经医生审核；",
          "- 没有稠密向量通道（环境无法安装嵌入模型），语义级改写（如「肚子不舒服」）仍然召回不到；",
          "- 知识库内容本身的医学正确性不在评测范围内。", ""]
    return "\n".join(L)


if __name__ == "__main__":
    rep = run()
    print((RESULTS / "rag_eval.md").read_text(encoding="utf-8"))
