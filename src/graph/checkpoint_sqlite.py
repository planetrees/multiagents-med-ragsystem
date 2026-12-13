"""Durable LangGraph checkpointer on stdlib sqlite3 (write-through over InMemorySaver).

Why not ``langgraph-checkpoint-sqlite``: it is not installed here. The in-memory saver
already keeps everything as ``(type, bytes)`` pairs, so persistence is a faithful
copy of those three maps (checkpoints, channel blobs, pending writes) into SQLite.
Reads are served from memory; every ``put`` / ``put_writes`` is written through, and
the maps are rebuilt from disk at start-up. That is what lets a graph paused by
``interrupt()`` be resumed after the process restarts.

Limits (be honest in review): single writer process, whole dataset held in RAM
(fine because finished runs are deleted and only awaiting-review threads remain),
no multi-replica coordination. For several replicas use Postgres.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from langgraph.checkpoint.memory import InMemorySaver

_SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL, ns TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
    ckpt_type TEXT NOT NULL, ckpt BLOB NOT NULL, meta_type TEXT NOT NULL, meta BLOB NOT NULL,
    parent_id TEXT, created REAL NOT NULL,
    PRIMARY KEY (thread_id, ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS blobs (
    thread_id TEXT NOT NULL, ns TEXT NOT NULL, channel TEXT NOT NULL, version TEXT NOT NULL,
    type TEXT NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY (thread_id, ns, channel, version)
);
CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL, ns TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL, idx INTEGER NOT NULL, channel TEXT NOT NULL,
    type TEXT NOT NULL, data BLOB NOT NULL, task_path TEXT NOT NULL,
    PRIMARY KEY (thread_id, ns, checkpoint_id, task_id, idx)
);
"""


class SqliteCheckpointSaver(InMemorySaver):
    def __init__(self, path: str, *, serde=None):
        super().__init__(serde=serde)
        self.path = path
        self._db_lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._load()

    # ---- recovery ----
    def _load(self) -> None:
        with self._db_lock:
            for t, ns, cid, ct, cb, mt, mb, parent, _ in self._db.execute(
                "SELECT thread_id, ns, checkpoint_id, ckpt_type, ckpt, meta_type, meta, parent_id, created FROM checkpoints"
            ):
                self.storage[t][ns][cid] = ((ct, bytes(cb)), (mt, bytes(mb)), parent)
            for t, ns, ch, ver, typ, data in self._db.execute(
                "SELECT thread_id, ns, channel, version, type, data FROM blobs"
            ):
                self.blobs[(t, ns, ch, json.loads(ver))] = (typ, bytes(data))
            for t, ns, cid, task_id, idx, ch, typ, data, path in self._db.execute(
                "SELECT thread_id, ns, checkpoint_id, task_id, idx, channel, type, data, task_path FROM writes"
            ):
                self.writes[(t, ns, cid)][(task_id, idx)] = (task_id, ch, (typ, bytes(data)), path)

    # ---- write-through ----
    # NOTE: the in-memory maps are mutated by LangGraph's parallel task threads. Every mutation
    # and the matching SQLite write happen under one lock, otherwise iterating `self.writes`
    # races with another thread's put_writes ("dictionary changed size during iteration").
    def put(self, config, checkpoint, metadata, new_versions):
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"]["checkpoint_ns"]
        cid = checkpoint["id"]
        with self._db_lock:
            out = super().put(config, checkpoint, metadata, new_versions)
            ckpt, meta, parent = self.storage[thread_id][ns][cid]
            self._db.execute("BEGIN")
            try:
                self._db.execute(
                    "INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?)",
                    (thread_id, ns, cid, ckpt[0], ckpt[1], meta[0], meta[1], parent, time.time()),
                )
                for ch, ver in new_versions.items():
                    typ, data = self.blobs[(thread_id, ns, ch, ver)]
                    self._db.execute(
                        "INSERT OR REPLACE INTO blobs VALUES (?,?,?,?,?,?)",
                        (thread_id, ns, ch, json.dumps(ver), typ, data),
                    )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return out

    def put_writes(self, config, writes, task_id, task_path=""):
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        cid = config["configurable"]["checkpoint_id"]
        with self._db_lock:
            super().put_writes(config, writes, task_id, task_path)
            self._db.execute("BEGIN")
            try:
                for (tid, idx), (_, ch, (typ, data), tpath) in self.writes[(thread_id, ns, cid)].items():
                    self._db.execute(
                        "INSERT OR REPLACE INTO writes VALUES (?,?,?,?,?,?,?,?,?)",
                        (thread_id, ns, cid, tid, idx, ch, typ, data, tpath),
                    )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def delete_thread(self, thread_id: str) -> None:
        with self._db_lock:
            super().delete_thread(thread_id)
            for table in ("checkpoints", "blobs", "writes"):
                self._db.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))

    # ---- retention ----
    def purge_older_than(self, ttl_seconds: float) -> int:
        """Delete whole threads whose newest checkpoint is older than ttl. Returns thread count."""
        cutoff = time.time() - ttl_seconds
        with self._db_lock:
            stale = [r[0] for r in self._db.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id HAVING MAX(created) < ?", (cutoff,)
            )]
        for thread_id in stale:
            self.delete_thread(thread_id)
        return len(stale)

    def thread_ids(self) -> list[str]:
        return [t for t, ns in self.storage.items() if any(ns.values())]

    def close(self) -> None:
        with self._db_lock:
            self._db.close()
