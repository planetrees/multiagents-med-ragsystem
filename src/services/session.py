"""Short-lived chat sessions for follow-up questions.

A session holds the last few answered turns: question, answer and the disease the
turn was about. Evidence text is never stored, and the key is scoped to the caller,
so one API key cannot read another's history. Entries expire, because questions can
contain personal details and must not accumulate.
"""

from __future__ import annotations

import hashlib
import json
import re

SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
# Pronouns that point back to the previous disease. A question that names a
# disease itself is never rewritten.
_REFERENCE = re.compile(r"这种疾病|这个病|这种病|该疾病|该病|此病|(?<!其)它")
ANSWER_CHARS = 400


class SessionStore:
    def __init__(self, kv, prefix: str, ttl: float, max_turns: int):
        self._kv, self._prefix, self._ttl, self._max = kv, prefix, ttl, max_turns

    def _key(self, principal: str, session_id: str) -> str:
        # Hash both parts: neither the caller id nor a client-chosen id becomes part of a raw key.
        digest = hashlib.sha256(f"{principal}\0{session_id}".encode()).hexdigest()[:32]
        return f"{self._prefix}:sess:{digest}"

    def load(self, principal: str, session_id: str) -> list[dict]:
        raw = self._kv.get(self._key(principal, session_id))
        try:
            turns = json.loads(raw) if raw else []
        except ValueError:
            return []
        return turns if isinstance(turns, list) else []

    def append(self, principal: str, session_id: str, turn: dict) -> None:
        # Read-modify-write is not atomic. Concurrent requests inside one session can lose a turn;
        # that costs context quality, not correctness, and is documented as a limit.
        turns = [*self.load(principal, session_id), {
            "q": turn["q"][:300], "a": turn["a"][:ANSWER_CHARS], "entity": turn.get("entity", "")}]
        self._kv.setex(self._key(principal, session_id), self._ttl,
                       json.dumps(turns[-self._max:], ensure_ascii=False))


def resolve_reference(question: str, turns: list[dict], find_disease) -> tuple[str, str | None]:
    """Rewrite one pronoun to the previous turn's disease. Deterministic, no model call.

    Returns ``(question, entity_used)``. Left unchanged when the question already
    names a disease, has no pronoun, or the previous turn had no disease.
    """
    entity = next((t.get("entity") for t in reversed(turns) if t.get("entity")), None)
    if not entity or not _REFERENCE.search(question) or find_disease(question):
        return question, None
    return _REFERENCE.sub(entity, question, count=1), entity
