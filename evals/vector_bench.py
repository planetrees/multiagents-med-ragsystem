"""Vector search latency of the engine this project really uses: sqlite-vec ``vec0`` (exact, brute-force KNN).

Data are random unit vectors, so this measures the engine (size, dimension, k), not retrieval quality.
Quality is in evals/evidence_eval.py. vec0 scans every vector, so recall@k is 1.0 by construction;
the recall check below exists so that swapping in an ANN index (HNSW/IVF) can be compared with the same harness.

    python -m evals.vector_bench
"""

from __future__ import annotations

import json
import os
import sqlite3
import statistics
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import sqlite_vec

RESULTS = Path(__file__).parent / "results"
DIM, K = 512, 40            # bge-small-zh-v1.5 is 512-d; rag._nearest asks for 40 candidates
SIZES = (1_000, 8_800, 50_000, 100_000)
QUERIES = 200

SQL = ("SELECT rowid, distance FROM vectors WHERE v MATCH ? AND k = ? ORDER BY distance")


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def unit(rng, n):
    x = rng.standard_normal((n, DIM), dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build(path: str, vectors: np.ndarray) -> float:
    conn = connect(path)
    conn.execute(f"CREATE VIRTUAL TABLE vectors USING vec0(v float[{DIM}] distance_metric=cosine)")
    t0 = time.perf_counter()
    with conn:
        conn.executemany("INSERT INTO vectors(rowid, v) VALUES (?, ?)",
                         ((i + 1, sqlite_vec.serialize_float32(v.tolist())) for i, v in enumerate(vectors)))
    elapsed = time.perf_counter() - t0
    conn.close()
    return elapsed


def pct(values, q):
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * q))], 2)


def query_latency(conn, queries) -> list[float]:
    out = []
    for q in queries:
        blob = sqlite_vec.serialize_float32(q.tolist())
        t0 = time.perf_counter()
        conn.execute(SQL, (blob, K)).fetchall()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def concurrent_qps(path: str, queries, threads: int) -> float:
    conns = [connect(path) for _ in range(threads)]
    per = len(queries) // threads

    def work(i):
        query_latency(conns[i], queries[i * per:(i + 1) * per])

    pool = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    t0 = time.perf_counter()
    [t.start() for t in pool]
    [t.join() for t in pool]
    wall = time.perf_counter() - t0
    [c.close() for c in conns]
    return round(per * threads / wall, 1)


def run() -> dict:
    rng = np.random.default_rng(20260101)
    queries = unit(rng, QUERIES)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for n in SIZES:
            vectors = unit(rng, n)
            path = os.path.join(tmp, f"v{n}.sqlite3")
            build_s = build(path, vectors)
            conn = connect(path)
            query_latency(conn, queries[:10])                                       # warm the page cache
            lat = query_latency(conn, queries)
            # Ground truth by numpy brute force on the first 50 queries.
            hit = total = 0
            for q in queries[:50]:
                truth = set((np.argsort(-(vectors @ q))[:K] + 1).tolist())
                got = {r[0] for r in conn.execute(SQL, (sqlite_vec.serialize_float32(q.tolist()), K))}
                hit, total = hit + len(truth & got), total + K
            conn.close()
            rows.append({
                "vectors": n, "dim": DIM, "k": K, "file_mb": round(os.path.getsize(path) / 1e6, 1),
                "build_s": round(build_s, 2), "p50_ms": pct(lat, 0.5), "p95_ms": pct(lat, 0.95),
                "mean_ms": round(statistics.fmean(lat), 2), "recall_at_k_vs_numpy": round(hit / total, 4),
                "qps_1_thread": concurrent_qps(path, queries, 1), "qps_4_threads": concurrent_qps(path, queries, 4)})
    report = {"engine": "sqlite-vec vec0 (exact KNN, cosine)", "cpu_count": os.cpu_count(), "rows": rows}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "vector_bench.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "vector_bench.md").write_text(render(report), encoding="utf-8")
    return report


def render(report: dict) -> str:
    lines = ["# 向量检索引擎基准（sqlite-vec vec0，精确 KNN；随机向量，本机单进程）", "",
             f"维度 {DIM}（与 bge-small-zh-v1.5 一致），k={K}（与 rag._nearest 一致），逻辑核数 {report['cpu_count']}。",
             "随机向量只衡量引擎，不衡量检索质量；vec0 为全量扫描，因此 recall@k 与 numpy 暴力解一致为 1.0。", "",
             "| 向量数 | 文件 MB | 建库 s | p50 ms | p95 ms | QPS(1线程) | QPS(4线程) | recall@40 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["rows"]:
        lines.append(f"| {r['vectors']:,} | {r['file_mb']} | {r['build_s']} | {r['p50_ms']} | {r['p95_ms']} | "
                     f"{r['qps_1_thread']} | {r['qps_4_threads']} | {r['recall_at_k_vs_numpy']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(run()))
