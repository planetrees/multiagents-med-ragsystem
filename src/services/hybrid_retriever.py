"""Hybrid retrieval over the offline disease KB: BM25 + symptom-overlap + RRF.

This is the dependency-free lexical baseline. services.rag uses these two channels
alongside sqlite-vec for the opt-in dense retrieval and reranking path.
The two channels fail differently, which is what makes fusing them worthwhile:

* BM25 over CJK bigrams tolerates partial phrasing (查询「发热」命中「咳嗽伴发热」) but scores
  disease descriptions that merely mention a word.
* Symptom-overlap uses only exact symptom entities (IDF-weighted) so it is precise, but it
  returns nothing when the user's wording is not a stored phrase.

Reciprocal Rank Fusion (k=60) merges the two rankings without needing score calibration.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

REVERSE_CUE = re.compile(
    "可能|会是|是什么病|什么病|哪些病|哪种病|什么原因|怎么回事|是不是|见于|引起|导致|是什么毛病|怎么了|什么问题"
)
_FILLER = re.compile(
    "请问|一下|是什么病|什么病|哪些病|哪种病|可能是|可能见于|可能|会是|见于|是什么原因|什么原因|怎么回事|"
    "是不是|是什么毛病|怎么了|什么问题|是什么|最近|老是|一直|总是|还|也|很|特别|而且|并且|伴有|伴|有点|感觉|的|了|吗|呢|啊|吧"
)
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+")


# Colloquial -> KB vocabulary. Written generically before the colloquial eval set was scored.
SYMPTOM_SYNONYMS: dict[str, str] = {
    "肚子疼": "腹痛", "肚子痛": "腹痛", "拉肚子": "腹泻", "拉稀": "腹泻", "想吐": "恶心", "发烧": "发热",
    "头疼": "头痛", "嗓子疼": "咽痛", "喉咙痛": "咽痛", "心慌": "心悸", "喘不上气": "呼吸困难", "气喘": "喘息",
    "睡不着": "失眠", "腰疼": "腰痛", "起疹子": "皮疹", "红疹子": "皮疹", "流鼻涕": "流涕", "怕冷": "畏寒",
    "没力气": "乏力", "浑身无力": "乏力", "尿痛": "尿道灼痛", "胸口疼": "胸痛", "咳痰": "咳嗽咳痰",
}


def normalise_query(text: str, synonyms: dict[str, str] | None = None) -> str:
    """Apply colloquial->vocabulary synonyms (longest first) to the raw question."""
    if not synonyms:
        return text
    for key in sorted(synonyms, key=len, reverse=True):
        if key in text:
            text = text.replace(key, synonyms[key])
    return text


def tokenize(text: str) -> list[str]:
    """CJK character bigrams (unigram for a single char run) + lowercase ASCII words."""
    tokens: list[str] = []
    for run in _CJK_RUN.findall(text):
        if "\u4e00" <= run[0] <= "\u9fff":
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run.lower())
    return tokens


def query_tokens(text: str) -> list[str]:
    cleaned = _FILLER.sub("，", text)
    return tokenize(cleaned)


@dataclass
class Candidate:
    disease: str
    score: float
    bm25_rank: int | None
    overlap_rank: int | None
    matched_symptoms: list[str]


class HybridRetriever:
    def __init__(self, diseases: dict, symptom_index: dict[str, list[str]], k1: float = 1.2,
                 b: float = 0.75, rrf_k: int = 60, desc_chars: int = 120):
        self.k1, self.b, self.rrf_k = k1, b, rrf_k
        self._names: list[str] = []
        self._len: list[int] = []
        self._post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._symptom_index = symptom_index
        self._disease_symptoms: dict[str, set[str]] = {}
        for rec in diseases.values():
            doc_id = len(self._names)
            self._names.append(rec.name)
            self._disease_symptoms[rec.name] = set(rec.symptoms)
            # symptoms are counted twice so they outweigh incidental words in the description
            tokens = tokenize(" ".join(rec.symptoms)) * 2 + tokenize(rec.name) + tokenize(rec.desc[:desc_chars])
            freq: dict[str, int] = defaultdict(int)
            for tok in tokens:
                freq[tok] += 1
            self._len.append(len(tokens))
            for tok, tf in freq.items():
                self._post[tok].append((doc_id, tf))
        self.n_docs = len(self._names)
        self._avg_len = (sum(self._len) / self.n_docs) if self.n_docs else 1.0

    # -- channels ---------------------------------------------------------------------
    def bm25(self, tokens: list[str], top_n: int = 100) -> tuple[list[tuple[str, float]], dict[str, int]]:
        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, int] = defaultdict(int)
        for tok in dict.fromkeys(tokens):
            postings = self._post.get(tok)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for doc_id, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self._len[doc_id] / self._avg_len)
                scores[doc_id] += idf * tf * (self.k1 + 1) / norm
                matched[doc_id] += 1
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
        return (
            [(self._names[i], s) for i, s in ranked],
            {self._names[i]: matched[i] for i, _ in ranked},
        )

    def overlap(self, symptoms: list[str], top_n: int = 100) -> list[tuple[str, float, list[str]]]:
        gain: dict[str, float] = defaultdict(float)
        hit: dict[str, list[str]] = defaultdict(list)
        for sym in dict.fromkeys(symptoms):
            owners = self._symptom_index.get(sym, ())
            if not owners:
                continue
            idf = math.log(1 + self.n_docs / len(owners))
            for name in owners:
                gain[name] += idf
                hit[name].append(sym)
        ranked = sorted(gain.items(), key=lambda item: item[1], reverse=True)[:top_n]
        return [(name, score, hit[name]) for name, score in ranked]

    # -- fusion -----------------------------------------------------------------------
    def search(self, question: str, symptoms: list[str], top_k: int = 8, mode: str = "rrf") -> dict:
        """mode: ``bm25`` | ``overlap`` | ``rrf``. Returns candidates plus acceptance evidence."""
        tokens = query_tokens(question)
        bm_ranked, bm_matched = self.bm25(tokens) if mode in ("bm25", "rrf") else ([], {})
        ov_ranked = self.overlap(symptoms) if mode in ("overlap", "rrf") else []
        bm_rank = {name: r for r, (name, _) in enumerate(bm_ranked, 1)}
        ov_rank = {name: r for r, (name, _, _) in enumerate(ov_ranked, 1)}
        ov_hit = {name: syms for name, _, syms in ov_ranked}

        if mode == "bm25":
            order = [(name, score) for name, score in bm_ranked]
        elif mode == "overlap":
            order = [(name, score) for name, score, _ in ov_ranked]
        else:
            fused: dict[str, float] = defaultdict(float)
            for name, rank in bm_rank.items():
                fused[name] += 1.0 / (self.rrf_k + rank)
            for name, rank in ov_rank.items():
                fused[name] += 1.0 / (self.rrf_k + rank)
            order = sorted(fused.items(), key=lambda item: item[1], reverse=True)

        candidates = [
            Candidate(name, score, bm_rank.get(name), ov_rank.get(name), ov_hit.get(name, []))
            for name, score in order[:top_k]
        ]
        top_matched = max((bm_matched.get(name, 0) for name, _ in bm_ranked[:top_k]), default=0)
        return {
            "candidates": candidates,
            "n_query_tokens": len(set(tokens)),
            "top_bm25_matched_tokens": top_matched,
        }
