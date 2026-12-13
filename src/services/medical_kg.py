"""Offline medical knowledge graph used by the Q&A surface.

The source is either a demo fixture or a compatible OpenKG disease dump
(one JSON object per line, as in RAGQnASystem). This module loads it into
memory and answers with the same attribute / relation vocabulary as that
project's Neo4j graph (疾病简介、疾病使用药品、疾病的症状, ...).

Neo4j is not contacted. Callers must surface `kg_mode="offline_json"` so a
demo answer is never described as a live Cypher query.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .hybrid_retriever import (
    REVERSE_CUE,
    SYMPTOM_SYNONYMS,
    HybridRetriever,
    normalise_query,
    query_tokens,
)


@dataclass(frozen=True)
class Features:
    """Switches that make every retrieval upgrade independently ablatable in evals."""

    aliases: bool = True          # colloquial intent aliases
    ascii_boundary: bool = True   # 'IV' must not match inside 'HIV'
    symptom_priority: bool = True  # reverse-lookup cue + longer symptom beats a short disease name
    guard: bool = True            # entity-acceptance guard, unknown-intent refusal, answerable flag
    hybrid: bool = True           # BM25 + symptom-overlap + RRF for symptom -> disease
    synonyms: bool = True         # colloquial -> vocabulary rewrite before reverse lookup

    @classmethod
    def legacy(cls) -> "Features":
        return cls(False, False, False, False, False, False)

# Longer keywords first is enforced at match time, same idea as RAGQnASystem
# intent_router: 「治疗周期」must win over 「治疗」.
_INTENT_SPECS: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    # keyword, extra aliases, kind, arg
    ("简介", ("是什么病", "是什么"), "attribute", "疾病简介"),
    ("病因", ("为什么会", "怎么得的"), "attribute", "疾病病因"),
    ("预防", ("如何预防", "怎么预防"), "attribute", "预防措施"),
    ("治疗周期", ("多久能好", "多长时间"), "attribute", "治疗周期"),
    ("治愈概率", ("能治好", "治愈率"), "attribute", "治愈概率"),
    ("易感人群", ("什么人容易", "易感"), "attribute", "疾病易感人群"),
    ("药品", ("吃什么药", "用什么药"), "relation", "疾病使用药品"),
    ("宜吃食物", ("宜吃", "吃什么好", "推荐吃"), "relation", "疾病宜吃食物"),
    ("忌吃食物", ("忌吃", "不能吃", "不要吃"), "relation", "疾病忌吃食物"),
    ("检查项目", ("做什么检查", "检查"), "relation", "疾病所需检查"),
    ("所属科目", ("什么科", "哪个科", "挂什么科"), "relation", "疾病所属科目"),
    ("治疗方法", ("怎么治", "如何治疗", "治疗"), "relation", "治疗的方法"),
    ("症状", ("有什么表现", "哪些症状", "什么症状"), "relation", "疾病的症状"),
    ("并发", ("并发症",), "relation", "疾病并发疾病"),
    ("生产商", ("哪家生产", "生产厂家", "厂商"), "drug_producer", "药品生产商"),
)

# Aliases added after diagnosing the legacy router on the DEV templates only (see evals/rag_templates.py).
_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "疾病简介": ("介绍", "了解一下"),
    "治疗周期": ("多久", "病程", "康复", "痊愈", "几天", "疗程", "恢复"),
    "疾病的症状": ("表现",),
    "疾病所属科目": ("科室", "哪一科", "哪科", "挂号"),
    "疾病使用药品": ("药物", "用药", "哪些药", "常用药"),
    "疾病忌吃食物": ("忌口", "不宜吃", "不适合吃", "避免吃"),
    "治疗的方法": ("怎么办", "怎么处理", "治疗方案"),
}

# Question words that must not be treated as a symptom fragment.
_FRAGMENT_STOP = {
    "可能", "见于", "哪些", "什么", "怎么", "如何", "疾病", "病人", "症状",
    "治疗", "不能", "这个", "请问", "有没有", "哪些病", "什么病", "见于哪",
}


@dataclass
class DiseaseRecord:
    name: str
    desc: str = ""
    cause: str = ""
    prevent: str = ""
    cure_lasttime: str = ""
    cured_prob: str = ""
    easy_get: str = ""
    drugs: list[str] = field(default_factory=list)
    do_eat: list[str] = field(default_factory=list)
    not_eat: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    departments: list[str] = field(default_factory=list)
    symptoms: list[str] = field(default_factory=list)
    cure_way: list[str] = field(default_factory=list)
    acompany: list[str] = field(default_factory=list)
    producers: list[dict] = field(default_factory=list)  # {drug, producer}
    line_no: int = 0  # 1-based line in the source JSONL, for citations

    def attribute(self, key: str) -> str:
        return {
            "疾病简介": self.desc,
            "疾病病因": self.cause,
            "预防措施": self.prevent,
            "治疗周期": self.cure_lasttime,
            "治愈概率": self.cured_prob,
            "疾病易感人群": self.easy_get,
        }.get(key, "")

    def relation(self, key: str) -> list[str]:
        return {
            "疾病使用药品": self.drugs,
            "疾病宜吃食物": self.do_eat,
            "疾病忌吃食物": self.not_eat,
            "疾病所需检查": self.checks,
            "疾病所属科目": self.departments,
            "疾病的症状": self.symptoms,
            "治疗的方法": self.cure_way,
            "疾病并发疾病": self.acompany,
        }.get(key, [])


def _as_str_list(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        value = [value]
    out = []
    for item in value:
        if isinstance(item, list):
            item = item[0] if item else ""
        if isinstance(item, str):
            text = item.strip()
            if text.endswith("..."):
                text = text[:-3].strip()
            if len(text) >= 2:
                out.append(text)
    return out


def _parse_producers(details) -> list[dict]:
    found = []
    for detail in details or []:
        if not isinstance(detail, str) or "," not in detail:
            continue
        drug, producer = [p.strip() for p in detail.split(",", 1)]
        if drug and producer:
            found.append({"drug": drug, "producer": producer})
    return found


def record_from_obj(obj: dict) -> DiseaseRecord | None:
    name = str(obj.get("name") or obj.get("名称") or "").strip()
    if len(name) < 2:
        return None
    drugs = _as_str_list(obj.get("common_drug")) + _as_str_list(obj.get("recommand_drug"))
    producers = _parse_producers(obj.get("drug_detail"))
    drugs.extend(p["drug"] for p in producers)
    # de-dupe, keep order
    drugs = list(dict.fromkeys(drugs))
    do_eat = list(dict.fromkeys(_as_str_list(obj.get("do_eat")) + _as_str_list(obj.get("recommand_eat"))))
    return DiseaseRecord(
        name=name,
        desc=str(obj.get("desc") or obj.get("疾病简介") or "").strip(),
        cause=str(obj.get("cause") or obj.get("疾病病因") or "").strip(),
        prevent=str(obj.get("prevent") or obj.get("预防措施") or "").strip(),
        cure_lasttime=str(obj.get("cure_lasttime") or obj.get("治疗周期") or "").strip(),
        cured_prob=str(obj.get("cured_prob") or obj.get("治愈概率") or "").strip(),
        easy_get=str(obj.get("easy_get") or obj.get("疾病易感人群") or "").strip(),
        drugs=drugs,
        do_eat=do_eat,
        not_eat=_as_str_list(obj.get("not_eat")),
        checks=_as_str_list(obj.get("check")),
        departments=_as_str_list(obj.get("cure_department")),
        symptoms=_as_str_list(obj.get("symptom")),
        cure_way=_as_str_list(obj.get("cure_way")),
        acompany=_as_str_list(obj.get("acompany")),
        producers=producers,
    )


_SUPPORTED_INTENTS = ["简介", "病因", "预防", "治疗周期", "治愈概率", "易感人群", "药品", "宜吃食物", "忌吃食物",
                      "检查项目", "所属科目", "治疗方法", "症状", "并发症", "生产商"]
_PUNCT = re.compile(r"[\s，。,.?？!！、；;：:\"'“”‘’（）()\-_/\\]+")
_LEFTOVER_FILLER = re.compile(
    "请问|一下|关于|告诉我|想知道|想问|我想|能不能|可不可以|可以|帮我|说说|讲讲|吗|呢|吧|啊|呀|的|了|我|想|是|有"
)
_STOP_TERMS = set(_FRAGMENT_STOP) | {
    word for keyword, aliases, _, _ in _INTENT_SPECS for word in (keyword, *aliases)
} | {w for aliases in _EXTRA_ALIASES.values() for w in aliases}


def _cjk_len(text: str) -> int:
    return len(re.sub(r"[\W_]+", "", text))


class MedicalKG:
    def __init__(self, records: list[DiseaseRecord], source: str, features: Features | None = None,
                 index_version: str = ""):
        self.source = source
        self.features = features or Features()
        self.index_version = index_version or "memory"
        self.skipped_lines = 0
        self.diseases: dict[str, DiseaseRecord] = {}
        self._by_initial: dict[str, list[str]] = defaultdict(list)
        self._symptom_initial: dict[str, list[str]] = defaultdict(list)
        self._drug_initial: dict[str, list[str]] = defaultdict(list)
        self.symptom_index: dict[str, list[str]] = defaultdict(list)
        self.drug_index: dict[str, list[dict]] = defaultdict(list)

        for rec in records:
            if rec.name in self.diseases:
                continue
            self.diseases[rec.name] = rec
            self._by_initial[rec.name[0]].append(rec.name)
            for sym in rec.symptoms:
                self.symptom_index[sym].append(rec.name)
            for sym in rec.symptoms:
                self._symptom_initial[sym[0]].append(sym)
            for drug in rec.drugs:
                self.drug_index[drug].append({"disease": rec.name, "producers": [
                    p["producer"] for p in rec.producers if p["drug"] == drug
                ]})
                self._drug_initial[drug[0]].append(drug)

        for bucket in self._by_initial.values():
            bucket.sort(key=len, reverse=True)
        for bucket in (self._symptom_initial, self._drug_initial):
            for names in bucket.values():
                # unique + longest first
                uniq = list(dict.fromkeys(names))
                uniq.sort(key=len, reverse=True)
                names[:] = uniq

        self.hybrid_build_seconds = 0.0
        self.retriever: HybridRetriever | None = None
        if self.features.hybrid:
            started = time.perf_counter()
            self.retriever = HybridRetriever(self.diseases, self.symptom_index)
            self.hybrid_build_seconds = time.perf_counter() - started

    @property
    def disease_count(self) -> int:
        return len(self.diseases)

    @classmethod
    def load(cls, path: Path, features: Features | None = None) -> "MedicalKG":
        records: list[DiseaseRecord] = []
        skipped = 0
        digest = hashlib.sha256()
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                digest.update(raw.encode("utf-8"))
                line = raw.strip().rstrip(",")
                if len(line) < 3:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                rec = record_from_obj(obj)
                if rec:
                    rec.line_no = line_no
                    records.append(rec)
        kg = cls(records, source=str(path), features=features, index_version=digest.hexdigest()[:12])
        kg.skipped_lines = skipped
        return kg

    # -- entity lookup ------------------------------------------------------------------
    def _occurs(self, name: str, text: str) -> bool:
        if name not in text:
            return False
        if not self.features.ascii_boundary:
            return True
        # An ASCII-alphanumeric edge must not be glued to another ASCII char: 'IV' is not in 'HIV'.
        start = 0
        while True:
            pos = text.find(name, start)
            if pos < 0:
                return False
            before = text[pos - 1] if pos > 0 else ""
            after = text[pos + len(name)] if pos + len(name) < len(text) else ""
            left_bad = name[0].isascii() and name[0].isalnum() and before.isascii() and before.isalnum()
            right_bad = name[-1].isascii() and name[-1].isalnum() and after.isascii() and after.isalnum()
            if not (left_bad or right_bad):
                return True
            start = pos + 1

    def _longest(self, text: str, buckets: dict[str, list[str]]) -> str | None:
        best = ""
        seen = set(text)
        for ch in seen:
            for name in buckets.get(ch, ()):
                if len(name) <= len(best):
                    # buckets are longest-first; once shorter than best, rest lose
                    break
                if self._occurs(name, text):
                    best = name
                    break
        return best or None

    def find_disease(self, text: str) -> str | None:
        return self._longest(text, self._by_initial)

    def find_symptom(self, text: str) -> str | None:
        return self._longest(text, self._symptom_initial)

    def find_drug(self, text: str) -> str | None:
        return self._longest(text, self._drug_initial)

    def symptom_terms(self, text: str) -> list[str]:
        """All exact, non-overlapping symptom entities in ``text``, longest first."""
        cands: list[tuple[str, int]] = []
        for ch in set(text):
            for name in self._symptom_initial.get(ch, ()):
                if len(name) > len(text) or name in _STOP_TERMS:
                    continue
                if self._occurs(name, text):
                    cands.append((name, text.find(name)))
        cands.sort(key=lambda item: (-len(item[0]), item[1]))
        taken: list[tuple[int, int]] = []
        out: list[str] = []
        for name, pos in cands:
            span = (pos, pos + len(name))
            if any(span[0] < b and a < span[1] for a, b in taken):
                continue
            taken.append(span)
            out.append(name)
        return out

    def symptom_fragment(self, question: str) -> tuple[str, list[str]]:
        """When the graph stores long phrases (咳嗽伴发热) and the user says 发热."""
        text = "".join(ch for ch in question if "\u4e00" <= ch <= "\u9fff")
        frags: list[str] = []
        for size in (3, 2):
            frags.extend(text[i:i + size] for i in range(max(0, len(text) - size + 1)))
        seen: set[str] = set()
        for frag in frags:
            if frag in seen or frag in _FRAGMENT_STOP:
                continue
            seen.add(frag)
            diseases: list[str] = []
            for name, linked in self.symptom_index.items():
                if frag in name:
                    diseases.extend(linked)
            if diseases:
                return frag, list(dict.fromkeys(diseases))[:8]
        return "", []

    def route_intents(self, question: str) -> list[dict]:
        """Keyword route. Each spec fires at most once; matched text is blanked."""
        pairs: list[tuple[str, dict]] = []
        for keyword, aliases, kind, arg in _INTENT_SPECS:
            spec = {"intent": keyword, "kind": kind, "arg": arg, "keyword": keyword}
            pairs.append((keyword, spec))
            extra = _EXTRA_ALIASES.get(arg, ()) if self.features.aliases else ()
            for alias in (*aliases, *extra):
                pairs.append((alias, {**spec, "keyword": alias}))
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        matched: list[dict] = []
        seen: set[str] = set()
        remaining = question
        for keyword, spec in pairs:
            if spec["arg"] in seen:
                continue
            if keyword in remaining:
                matched.append(spec)
                seen.add(spec["arg"])
                remaining = remaining.replace(keyword, "\x00" * len(keyword))
        return matched

    # -- answering ----------------------------------------------------------------------
    def _cite(self, rec: DiseaseRecord, field_name: str) -> dict:
        return {"source": Path(self.source).name, "line": rec.line_no, "disease": rec.name, "field": field_name}

    def _disease_hits(self, rec: DiseaseRecord, intents: list[dict], drug_name: str | None) -> list[dict]:
        hits: list[dict] = []
        for spec in intents:
            if spec["kind"] == "attribute":
                value = rec.attribute(spec["arg"])
                hits.append({"intent": spec["intent"], "relation": spec["arg"], "value": value,
                             "values": [], "found": bool(value),
                             "evidence": [self._cite(rec, spec["arg"])] if value else []})
            elif spec["kind"] == "relation":
                values = rec.relation(spec["arg"])
                hits.append({"intent": spec["intent"], "relation": spec["arg"], "value": "",
                             "values": values[:12], "found": bool(values),
                             "evidence": [self._cite(rec, spec["arg"])] if values else []})
            elif spec["kind"] == "drug_producer" and drug_name:
                producers = sorted({p for row in self.drug_index.get(drug_name, []) for p in row["producers"]})
                hits.append({"intent": spec["intent"], "relation": spec["arg"], "value": "",
                             "values": producers[:12], "found": bool(producers), "evidence": []})
        return hits

    def _leftover(self, question: str, entity: str) -> str:
        rest = _PUNCT.sub("", question.replace(entity, ""))
        return _LEFTOVER_FILLER.sub("", rest)

    def answer(self, question: str) -> dict:
        started = time.perf_counter()
        question = (question or "").strip()
        stages: dict[str, float] = {}
        if self.features.guard:
            result = self._answer_guarded(question, stages)
        else:
            result = self._answer_legacy(question, stages)
        stages["total"] = round((time.perf_counter() - started) * 1000, 3)
        result["trace"] = {"stages_ms": stages, "index_version": self.index_version, "route": result.pop("_route", "")}
        result["index_version"] = self.index_version
        return result

    def _envelope(self, question, entity, intents, hits, text, answerable, reason, route) -> dict:
        return {
            "question": question,
            "kg_mode": "offline_json",
            "neo4j_connected": False,
            "source": Path(self.source).name,  # basename only: never leak server paths
            "disease_count": self.disease_count,
            "entity": entity,
            "intents": intents,
            "hits": hits,
            "answerable": answerable,
            "refusal_reason": reason,
            "answer": text,
            "disclaimer": "离线疾病图谱检索结果，仅供演示，不构成诊疗建议。未连接 Neo4j。",
            "_route": route,
        }

    def _answer_guarded(self, question: str, stages: dict[str, float]) -> dict:
        f = self.features
        if _cjk_len(question) < 2:
            return self._envelope(question, None, [], [], _render_refusal("too_short"), False, "too_short", "refuse")

        t = time.perf_counter()
        intents = self.route_intents(question)
        stages["intent"] = round((time.perf_counter() - t) * 1000, 3)
        wants_drug = any(item["kind"] == "drug_producer" for item in intents)

        t = time.perf_counter()
        disease_name = None if wants_drug else self.find_disease(question)
        if disease_name in _STOP_TERMS:
            disease_name = None
        drug_name = self.find_drug(question) if wants_drug else None
        normalised = normalise_query(question, SYMPTOM_SYNONYMS) if f.synonyms else question
        sym_terms = self.symptom_terms(normalised)
        stages["entity"] = round((time.perf_counter() - t) * 1000, 3)
        # Keywords that live INSIDE the disease name (并发症白内障, 药物性食管炎, ...引起的头痛) are not user intent.
        masked = question.replace(disease_name, "\x00" * len(disease_name)) if disease_name else question
        if disease_name:
            intents = self.route_intents(masked)
        cue = bool(REVERSE_CUE.search(masked))
        if (f.symptom_priority and disease_name and cue and sym_terms
                and (len(sym_terms) >= 2 or len(sym_terms[0]) > len(disease_name))):
            # 「咳嗽,发热,胸痛可能是什么病」: 咳嗽 is also a disease name, but the user lists symptoms
            disease_name = None

        if disease_name:
            rec = self.diseases[disease_name]
            if not intents:
                if len(self._leftover(question, disease_name)) > 2:
                    text = _render_refusal("intent_not_understood")
                    return self._envelope(question, {"type": "疾病", "name": disease_name}, [], [], text,
                                          False, "intent_not_understood", "disease_refuse")
                intents = [{"intent": "简介", "kind": "attribute", "arg": "疾病简介", "keyword": "简介"}]
            hits = self._disease_hits(rec, intents, drug_name)
            ok = any(h["found"] for h in hits)
            return self._envelope(
                question, {"type": "疾病", "name": disease_name}, [i["intent"] for i in intents], hits,
                _render_answer(disease_name, None, None, hits), ok, "" if ok else "field_empty", "disease")

        if drug_name and wants_drug:
            producers = sorted({p for row in self.drug_index.get(drug_name, []) for p in row["producers"]})
            hit = {"intent": "生产商", "relation": "药品生产商", "value": "", "values": producers,
                   "found": bool(producers), "evidence": [],
                   "related_diseases": [row["disease"] for row in self.drug_index.get(drug_name, [])][:8]}
            return self._envelope(question, {"type": "药品", "name": drug_name}, ["生产商"], [hit],
                                  _render_answer(None, drug_name, None, [hit]), bool(producers),
                                  "" if producers else "field_empty", "drug")

        # Symptom -> disease. Accepted only with an explicit reverse cue, or when the symptom IS the question.
        covered = sum(len(s) for s in sym_terms)
        symptom_is_question = bool(sym_terms) and covered / max(1, _cjk_len(question)) >= 0.8
        if cue or symptom_is_question:
            result = self._reverse_lookup(question, normalised, sym_terms, stages)
            if result:
                return result
        return self._envelope(question, None, [], [], _render_refusal("no_entity"), False, "no_entity", "refuse")

    def _reverse_lookup(self, question: str, normalised: str, sym_terms: list[str],
                        stages: dict[str, float]) -> dict | None:
        f = self.features
        t = time.perf_counter()
        if f.hybrid and self.retriever is not None:
            text, terms = normalised, sym_terms
            found = self.retriever.search(text, terms, top_k=8, mode="rrf")
            stages["retrieve"] = round((time.perf_counter() - t) * 1000, 3)
            cands = found["candidates"]
            need = min(2, found["n_query_tokens"])
            grounded = bool(terms) or found["top_bm25_matched_tokens"] >= max(1, need)
            if not cands or not grounded:
                return None
            label = "、".join(terms[:3]) if terms else "、".join(
                s for s in _PUNCT.split(_strip_cues(text)) if s) or question
            names = [c.disease for c in cands]
            hit = {
                "intent": "症状反查", "relation": "症状对应疾病", "value": "", "values": names, "found": True,
                "candidates": [{"disease": c.disease, "rrf": round(c.score, 5), "bm25_rank": c.bm25_rank,
                                "overlap_rank": c.overlap_rank, "matched_symptoms": c.matched_symptoms}
                               for c in cands],
                "evidence": [self._cite(self.diseases[n], "疾病的症状") for n in names],
            }
            return self._envelope(question, {"type": "症状", "name": label}, ["症状反查"], [hit],
                                  _render_answer(None, None, label, [hit]), True, "", "hybrid")
        # hybrid disabled: exact symptom, else short fragment (original behaviour, still guarded)
        if sym_terms:
            diseases = self.symptom_index.get(sym_terms[0], [])[:8]
            hit = {"intent": "症状反查", "relation": "症状对应疾病", "value": "", "values": diseases,
                   "found": bool(diseases), "evidence": []}
            return self._envelope(question, {"type": "症状", "name": sym_terms[0]}, ["症状反查"], [hit],
                                  _render_answer(None, None, sym_terms[0], [hit]), bool(diseases), "", "symptom")
        fragment, diseases = self.symptom_fragment(question)
        if not fragment:
            return None
        hit = {"intent": "症状片段反查", "relation": f"症状描述含「{fragment}」的疾病", "value": "",
               "values": diseases, "found": bool(diseases), "evidence": []}
        return self._envelope(question, {"type": "症状", "name": fragment}, ["症状片段反查"], [hit],
                              _render_answer(None, None, fragment, [hit]), bool(diseases), "", "fragment")

    def _answer_legacy(self, question: str, stages: dict[str, float]) -> dict:
        """The original router, kept verbatim as the ablation baseline."""
        intents = self.route_intents(question) if question else []
        wants_drug = any(item["kind"] == "drug_producer" for item in intents)
        disease_name = None if wants_drug else self.find_disease(question)
        drug_name = self.find_drug(question) if wants_drug or not disease_name else None
        symptom_name = None
        if not disease_name and not drug_name:
            symptom_name = self.find_symptom(question)

        hits: list[dict] = []
        if disease_name:
            rec = self.diseases[disease_name]
            if not intents:
                intents = [{"intent": "简介", "kind": "attribute", "arg": "疾病简介", "keyword": "简介"}]
            hits = self._disease_hits(rec, intents, drug_name)
        elif drug_name and wants_drug:
            producers = sorted({p for row in self.drug_index.get(drug_name, []) for p in row["producers"]})
            hits.append({"intent": "生产商", "relation": "药品生产商", "value": "", "values": producers,
                         "found": bool(producers), "evidence": [],
                         "related_diseases": [row["disease"] for row in self.drug_index.get(drug_name, [])][:8]})
        elif symptom_name:
            diseases = self.symptom_index.get(symptom_name, [])[:8]
            hits.append({"intent": "症状反查", "relation": "症状对应疾病", "value": "", "values": diseases,
                         "found": bool(diseases), "evidence": []})
        else:
            fragment, diseases = self.symptom_fragment(question)
            if fragment:
                symptom_name = fragment
                hits.append({"intent": "症状片段反查", "relation": f"症状描述含「{fragment}」的疾病",
                             "value": "", "values": diseases, "found": bool(diseases), "evidence": []})

        entity = (
            {"type": "疾病", "name": disease_name} if disease_name
            else {"type": "药品", "name": drug_name} if drug_name
            else {"type": "症状", "name": symptom_name} if symptom_name
            else None
        )
        shown = [item["intent"] for item in intents] or (["症状反查"] if symptom_name else [])
        return self._envelope(question, entity, shown, hits,
                              _render_answer(disease_name, drug_name, symptom_name, hits),
                              bool(hits) and any(h["found"] for h in hits), "", "legacy")


def _strip_cues(text: str) -> str:
    return re.sub("|".join(["请问", "是什么病", "什么病", "哪些病", "哪种病", "可能见于", "可能是", "可能", "会是", "见于",
                            "什么原因", "怎么回事", "是不是", "是什么毛病", "怎么了", "什么问题"]), " ", text)


def _clip(text: str, limit: int = 360) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _render_refusal(reason: str) -> str:
    if reason == "intent_not_understood":
        return ("识别到了疾病，但没听懂你想问哪一项，所以不猜。可以问：" + "、".join(_SUPPORTED_INTENTS[:10]) + "。")
    if reason == "too_short":
        return "问题太短，无法判断意图。请带上病名、症状或药名，例如「肺炎有哪些症状」。"
    return ("知识图谱里没有对上疾病、症状或药品，所以不回答，也不编造。"
            "换一个病名试试，例如「肺炎有哪些症状」；症状反查请带上「可能是什么病」之类的说法。")


def _render_answer(disease: str | None, drug: str | None, symptom: str | None, hits: list[dict]) -> str:
    if not hits:
        return "知识图谱里没有对上疾病、症状或药品。换一个病名试试，例如「肺炎有哪些症状」。"
    lines = []
    if disease:
        lines.append(f"疾病：{disease}（离线 JSON 图谱，不是 Neo4j 实时查询）")
    elif drug:
        lines.append(f"药品：{drug}")
    elif symptom:
        lines.append(f"症状：{symptom}。下面是图谱里带有该症状的部分疾病，不是诊断。")
    for hit in hits:
        if hit.get("value"):
            lines.append(f"{hit['relation']}：{_clip(hit['value'])}")
        elif hit.get("values"):
            lines.append(f"{hit['relation']}：{'、'.join(hit['values'])}")
        else:
            lines.append(f"{hit['relation']}：图谱中无此项。")
    return "\n".join(lines)


def bundled_demo_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "kg_demo.jsonl"


def resolve_kg_path(explicit: str = "") -> Path:
    chosen = explicit or os.environ.get("MEDICAL_KG_JSON", "")
    if not chosen:
        try:
            from ..config.settings import get_settings
            chosen = get_settings().medical_kg_json
        except Exception:
            chosen = ""
    if chosen:
        path = Path(chosen)
        if path.is_file():
            return path
        raise FileNotFoundError(f"MEDICAL_KG_JSON 不存在: {path}")
    demo = bundled_demo_path()
    # Preserve the original multi-project checkout's dataset selection. A standalone
    # installation must not implicitly load files from outside its own directory.
    root = demo.parent.parent
    if root.name == "python" and (root.parent / "java").is_dir() and (root.parent / "go").is_dir():
        full = root.parent.parent / "RAGQnASystem-main" / "data" / "medical.json"
        if full.is_file():
            return full
    if demo.is_file():
        return demo
    raise FileNotFoundError("缺少 data/kg_demo.jsonl，请设置 MEDICAL_KG_JSON。")


_kg: MedicalKG | None = None
_kg_lock = threading.Lock()


def get_medical_kg(explicit: str = "") -> MedicalKG:
    global _kg
    if explicit:
        return MedicalKG.load(resolve_kg_path(explicit))
    if _kg is None:
        with _kg_lock:
            if _kg is None:
                _kg = MedicalKG.load(resolve_kg_path())
    return _kg


def reload_medical_kg(explicit: str = "") -> MedicalKG:
    """Build the new index first, then swap the reference. In-flight queries keep the old object."""
    global _kg
    fresh = MedicalKG.load(resolve_kg_path(explicit))
    with _kg_lock:
        _kg = fresh
    return fresh


def reset_medical_kg() -> None:
    global _kg
    with _kg_lock:
        _kg = None
