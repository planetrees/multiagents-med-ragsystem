"""WeaveSearch: offline indexing, sqlite-vec kNN, three-way RRF and reranking.

Build with `python -m src.services.rag`. No implicit indexing in a request.
The demo backend tests the plumbing; only FastEmbed runs learned models.
"""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock

import sqlite_vec

from ..config.settings import get_settings
from .hybrid_retriever import SYMPTOM_SYNONYMS, normalise_query, query_tokens, tokenize
from .medical_kg import DiseaseRecord, MedicalKG, get_medical_kg


class IndexUnavailable(RuntimeError):
    """Index not built, stale or incompatible with the selected models."""


def document(rec: DiseaseRecord) -> str:
    # A record is the citation boundary. Bound each field so a long description
    # cannot crowd symptoms or departments out of the model context.
    fields = (
        ("疾病", rec.name), ("症状", "、".join(rec.symptoms)[:140]),
        ("科室", "、".join(rec.departments)[:48]), ("检查", "、".join(rec.checks)[:80]),
        ("简介", rec.desc[:140]),
    )
    return "；".join(f"{k}：{v}" for k, v in fields if v)


class DemoModels:
    """Reproducible lexical baseline, not a pretrained semantic encoder."""

    embedding_name = "hash-bigram-384-v1"
    reranker_name = "token-coverage-v1"

    def encode(self, texts, *, query=False):
        for text in texts:
            vector = [0.0] * 384
            for token in set(tokenize(text)):
                bucket = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
                vector[bucket % 384] += 1.0
            yield vector

    def rerank(self, query, docs):
        terms = set(query_tokens(query))
        return [len(terms.intersection(tokenize(doc))) / max(len(terms), 1) for doc in docs]


class NeuralModels:
    """CPU inference with FastEmbed's bi-encoder and query-document cross-encoder."""

    def __init__(self, embedding_name, reranker_name):
        from fastembed import TextEmbedding

        self.embedding_name, self.reranker_name = embedding_name, reranker_name
        self.encoder = TextEmbedding(model_name=embedding_name, threads=2)
        self.ranker = None
        self._rank_lock = Lock()

    def encode(self, texts, *, query=False):
        embed = self.encoder.query_embed if query else self.encoder.passage_embed
        return embed(texts, batch_size=16)

    def rerank(self, query, docs):
        # Building the corpus does not require the much larger reranker.
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        with self._rank_lock:
            if self.ranker is None:
                self.ranker = TextCrossEncoder(model_name=self.reranker_name, threads=2)
            return list(self.ranker.rerank(query, docs, batch_size=4))


_model_lock = Lock()


@lru_cache(maxsize=1)
def _load_models(backend, embedding, reranker):
    if backend == "demo":
        return DemoModels()
    return NeuralModels(embedding, reranker)


def get_models(settings):
    with _model_lock:
        return _load_models(settings.rag_backend, settings.rag_embedding_model, settings.rag_rerank_model)


def _index_path(kg, settings):
    model = settings.rag_embedding_model if settings.rag_backend == "fastembed" else DemoModels.embedding_name
    key = f"record-v1:{kg.index_version}:{settings.rag_backend}:{model}"
    return Path(settings.rag_index_dir) / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".sqlite3")


@contextmanager
def _db(path, *, readonly):
    uri = path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rw")
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        with conn:
            yield conn
    finally:
        conn.close()


def _blob(vector, dim):
    if not 0 < dim <= 8192 or len(vector) != dim or not 0 < math.hypot(*vector) < math.inf:
        raise ValueError("Invalid embedding dimension or norm")
    return sqlite_vec.serialize_float32(vector)


def build_index(kg: MedicalKG, settings) -> Path:
    """Publish only a complete index. A failed rebuild leaves the old snapshot intact."""
    models = get_models(settings)
    path = _index_path(kg, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not kg.diseases:
        raise ValueError("Empty knowledge base")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        records = list(kg.diseases.values())
        vectors = models.encode([document(r) for r in records])
        with _db(tmp, readonly=False) as db:
            db.execute("CREATE TABLE meta(version TEXT, model TEXT, dim INTEGER, n INTEGER)")
            db.execute("CREATE TABLE docs(id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
            for i, (rec, vector) in enumerate(zip(records, vectors, strict=True), 1):
                if i == 1:
                    dim = len(vector)
                    data = _blob(vector, dim)
                    db.execute(f"CREATE VIRTUAL TABLE vectors USING vec0(v float[{dim}] distance_metric=cosine)")
                else:
                    data = _blob(vector, dim)
                db.execute("INSERT INTO docs VALUES (?, ?)", (i, rec.name))
                db.execute("INSERT INTO vectors(rowid,v) VALUES (?, ?)", (i, data))
            db.execute("INSERT INTO meta VALUES (?,?,?,?)",
                       (kg.index_version, models.embedding_name, dim, len(records)))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _nearest(path, kg, models, text, limit):
    with _db(path, readonly=True) as db:
        version, model, dim, n = db.execute("SELECT * FROM meta").fetchone()
        if (version, model, n) != (kg.index_version, models.embedding_name, kg.disease_count):
            raise IndexUnavailable("Index metadata mismatch")
        query = next(iter(models.encode([text], query=True)))
        rows = db.execute(
            "SELECT docs.name, knn.distance FROM "
            "(SELECT rowid, distance FROM vectors WHERE v MATCH ? AND k = ? ORDER BY distance) knn "
            "JOIN docs ON docs.id = knn.rowid ORDER BY knn.distance, docs.id",
            (_blob(query, dim), limit),
        )
        return {name: 1.0 - distance for name, distance in rows}


def retrieve(kg: MedicalKG, question: str, top_k: int = 4, *, settings=None) -> dict:
    settings = settings or get_settings()
    path = _index_path(kg, settings)
    if not path.is_file() or kg.retriever is None:
        raise IndexUnavailable("Build the current index with python -m src.services.rag")
    models = get_models(settings)
    text = normalise_query(question.strip(), SYMPTOM_SYNONYMS)
    tokens = query_tokens(text)
    result = {"index_version": kg.index_version, "embedding": models.embedding_name,
              "reranker": models.reranker_name if settings.rag_rerank_enabled else None, "candidates": []}
    if not tokens:
        return result
    symptoms = kg.symptom_terms(text)
    disease = kg.find_disease(text)
    # Some KBs list symptoms such as 咳嗽 as diseases too. A multi-symptom
    # query must not be reduced to that one incidental match.
    if len(symptoms) >= 2 and disease in symptoms:
        disease = None
    fields = {}
    if disease:
        lookup = kg.answer(text)
        if lookup.get("refusal_reason") in {"intent_not_understood", "field_empty"}:
            return result
        # The vector document is a summary. Fetch the actual requested fields
        # (e.g. prevention) from the same record before sending evidence to the LLM.
        if lookup["entity"] == {"type": "疾病", "name": disease}:
            for hit in lookup["hits"]:
                if hit["found"]:
                    fields[hit["relation"]] = (hit["value"] or "、".join(hit["values"]))[:360]
    limit = 40
    bm, _ = kg.retriever.bm25(tokens, top_n=limit)
    overlap = kg.retriever.overlap(symptoms, top_n=limit)
    dense = _nearest(path, kg, models, text, limit)
    ranks = {}
    for channel, names in (
        ("bm25", [n for n, _ in bm]), ("symptom", [n for n, *_ in overlap]), ("vector", dense),
    ):
        for rank, name in enumerate(names, 1):
            ranks.setdefault(name, {})[channel] = rank
    if disease:
        ranks.setdefault(disease, {})
    scores = {name: sum(1 / (60 + r) for r in channels.values()) for name, channels in ranks.items()}
    # Keep an exact disease lookup anchored; do not substitute a namesake on a field query.
    pool = [disease] if disease else sorted(scores, key=scores.get, reverse=True)[:max(16, top_k)]
    docs = [document(kg.diseases[n]) for n in pool]
    if not docs:
        return result
    reranked = models.rerank(text, docs) if settings.rag_rerank_enabled else [None] * len(pool)
    scored = zip(pool, docs, reranked, strict=True)
    for prior_rank, (name, doc, raw) in enumerate(scored, 1):
        score = float(raw) if settings.rag_rerank_enabled else None
        if score is not None and not math.isfinite(score):
            raise ValueError("Invalid reranker score")
        # A nearest neighbour always exists. Hash collisions alone are not evidence.
        lexical = set(tokens).intersection(tokenize(doc))
        if not disease and not lexical and (settings.rag_backend == "demo" or dense.get(name, 0) < 0.65):
            continue
        rec = kg.diseases[name]
        if fields:
            doc = f"疾病：{name}；" + "；".join(f"{k}：{v}" for k, v in fields.items())
        result["candidates"].append({
            "disease": name, "text": doc, "ranks": ranks[name],
            "rrf": round(scores[name], 7), "rrf_rank": prior_rank, "similarity": dense.get(name),
            "rerank_score": round(score, 6) if score is not None else None,
            "evidence": kg._cite(rec, "、".join(fields) or "疾病记录"),
        })
    if settings.rag_rerank_enabled:
        result["candidates"].sort(key=lambda c: (c["rerank_score"], c["rrf"]), reverse=True)
    result["candidates"] = result["candidates"][:top_k]
    return result


if __name__ == "__main__":
    kg = get_medical_kg()
    built = build_index(kg, get_settings())
    print(f"sqlite-vec: {kg.disease_count} records, {kg.index_version}, {built.name}")
